# Adapted from https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/common/chunk_o.py
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang


import torch
import triton
import triton.language as tl

from freetoken.kernel.fla.index import prepare_chunk_indices
from freetoken.kernel.fla.op import exp, safe_exp
from freetoken.kernel.fla.utils import (
    autotune_cache_kwargs,
    check_shared_mem,
    fla_autotune_sm89_enabled,
    is_nvidia_hopper,
)

BKV_LIST = [64, 128] if check_shared_mem() else [32, 64]
NUM_WARPS = [2, 4] if is_nvidia_hopper else [2, 4, 8]

# Pre-tuned SM89 (100 KiB SMEM/SM) static config: BK=128, BV=128 fits in 65.5 KiB SMEM
# with 0 register spills (197 regs/thread, nw=8) and halves redundant q/k/g loads and
# q @ k^T matmuls across the V=128 dimension compared to BV=64.
_CHUNK_O_SM89_ADA_CONFIG = triton.Config(
    {"BK": 128, "BV": 128}, num_warps=8, num_stages=2
)
_CHUNK_O_BASELINE_CONFIG = triton.Config(
    {"BK": 128, "BV": 64}, num_warps=4, num_stages=2
)
# Single-config list retained for API/test compatibility; zero runtime autotune search.
_CHUNK_O_AUTOTUNE_CONFIGS = [
    _CHUNK_O_SM89_ADA_CONFIG if check_shared_mem("ada") else _CHUNK_O_BASELINE_CONFIG
]


def select_sm89_chunk_o_config(
    K: int,
    V: int,
    BT: int,
    *,
    has_ada_smem: bool | None = None,
) -> tuple[int, int, int, int]:
    """Static pre-tuned SM89 ``(BK, BV, num_warps, num_stages)`` for ``chunk_fwd_kernel_o``.

    Eliminates runtime multi-config Triton autotune stalls while keeping the fast SM89
    ``BK=128, BV=128`` tile geometry (0 spills, 65.5 KiB SMEM on Ada for ``BT=64``;
    16-24 KiB SMEM with ``num_warps=4`` for short ``BT <= 32``).
    """
    ada = check_shared_mem("ada") if has_ada_smem is None else bool(has_ada_smem)
    if ada and K >= 128 and V >= 128:
        nw = 8 if BT >= 64 else 4
        return (128, 128, nw, 2)
    bk = 128 if K >= 128 else max(32, triton.next_power_of_2(max(1, K)))
    bv = 64 if V >= 64 else max(32, triton.next_power_of_2(max(1, V)))
    return (bk, bv, 4, 2)


@triton.jit(do_not_specialize=["T"])
def chunk_fwd_kernel_o(
    q,
    k,
    v,
    h,
    g,
    o,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_v, i_t, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = (
            tl.load(chunk_indices + i_t * 2).to(tl.int32),
            tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32),
        )
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos, eos = i_b * T, i_b * T + T

    # offset calculation
    q += (bos * Hg + i_h // (H // Hg)) * K
    k += (bos * Hg + i_h // (H // Hg)) * K
    v += (bos * H + i_h) * V
    o += (bos * H + i_h) * V
    h += (i_tg * H + i_h).to(tl.int64) * V * K

    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    b_A = tl.zeros([BT, BT], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        p_q = tl.make_block_ptr(
            q, (T, K), (Hg * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
        )
        p_k = tl.make_block_ptr(
            k, (K, T), (1, Hg * K), (i_k * BK, i_t * BT), (BK, BT), (0, 1)
        )
        p_h = tl.make_block_ptr(
            h, (V, K), (K, 1), (i_v * BV, i_k * BK), (BV, BK), (1, 0)
        )
        # [BT, BK]
        b_q = tl.load(p_q, boundary_check=(0, 1))
        # [BK, BT]
        b_k = tl.load(p_k, boundary_check=(0, 1))
        # [BV, BK]
        b_h = tl.load(p_h, boundary_check=(0, 1))

        # [BT, BK] @ [BK, BV] -> [BT, BV]
        b_o += tl.dot(b_q, tl.trans(b_h))
        # [BT, BK] @ [BK, BT] -> [BT, BT]
        b_A += tl.dot(b_q, b_k)

    if USE_G:
        g += bos * H + i_h
        p_g = tl.make_block_ptr(g, (T,), (H,), (i_t * BT,), (BT,), (0,))
        b_g = tl.load(p_g, boundary_check=(0,))
        b_o = b_o * exp(b_g)[:, None]
        b_A = b_A * safe_exp(b_g[:, None] - b_g[None, :])

    o_i = tl.arange(0, BT)
    m_A = o_i[:, None] >= o_i[None, :]
    b_A = tl.where(m_A, b_A, 0)

    p_v = tl.make_block_ptr(
        v, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
    )
    p_o = tl.make_block_ptr(
        o, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
    )
    b_v = tl.load(p_v, boundary_check=(0, 1))

    # to fix mma -> mma layout conversion
    # already solved by triton v3.2 or higher
    b_o = b_o * scale + tl.dot(b_A.to(b_v.dtype), b_v) * scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0, 1))


chunk_fwd_kernel_o_autotuned = triton.autotune(
    configs=_CHUNK_O_AUTOTUNE_CONFIGS,
    key=["H", "K", "V", "BT"],
    **autotune_cache_kwargs,
)(chunk_fwd_kernel_o)


def chunk_fwd_o(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor | None = None,  # cumsum of log decay
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
) -> torch.Tensor:
    B, T, Hg, K, V = *q.shape, v.shape[-1]
    H = v.shape[-2]
    BT = min(chunk_size, max(16, triton.next_power_of_2(T)))
    chunk_indices = (
        prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    )
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    if scale is None:
        scale = k.shape[-1] ** -0.5

    o = torch.zeros_like(v)

    if fla_autotune_sm89_enabled():
        bk, bv, nw, ns = select_sm89_chunk_o_config(K, V, BT)
    else:
        bk, bv, nw, ns = 128, 64, 4, 2

    grid = (triton.cdiv(V, bv), NT, B * H)
    chunk_fwd_kernel_o[grid](
        q,
        k,
        v,
        h,
        g,
        o,
        cu_seqlens,
        chunk_indices,
        scale,
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        BK=bk,
        BV=bv,
        USE_G=g is not None,
        IS_VARLEN=cu_seqlens is not None,
        num_warps=nw,
        num_stages=ns,
    )
    return o
