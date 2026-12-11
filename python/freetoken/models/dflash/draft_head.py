"""Online 4-bit W4A16 (``uint4b8`` g32) & dynamic vocab-compressed draft ``lm_head`` for DFlash2.

Controlled by ``FREETOKEN_DFLASH_DRAFT_HEAD``:
  - ``vocab_q4`` (default): combines 4-bit W4A16 quantization over a static compressed vocabulary
    (default ~106K low-rank BPE tokens + special tail, or ``FREETOKEN_DFLASH_VOCAB_PATH``)
    with a CUDA-graph-safe dynamic prompt/context ring buffer (~8x less HBM read).
  - ``q4``: online-quantizes the local target ``lm_head`` shard to symmetric 4-bit group-32
    (Marlin ``uint4b8`` on CUDA ``sm_89`` when available, Triton W4A16 fallback, exact CPU ref),
    cutting draft head HBM reads by ~3.5x.
  - ``off``: DFlash2 scores the full target ``lm_head`` directly.

The target model's ``lm_head`` is read-only and untouched; target verification still scores
the full vocabulary so ``KL = 0.0`` always holds.

References:
  - PolyStrata ``engine/src/poly/draft_head_q4.cuh`` (``9fb8d0ce0``)
  - basalt ``include/basalt/models/qwen4exp/decode/dflash2_vocab_map.hpp`` (``a23647f41``)
  - infernix ``src/ops/screened_head/screened_head.cu`` (``59e1e947d``)
"""

from __future__ import annotations

import json
import os
import struct
from collections.abc import Iterable, Sequence
from pathlib import Path

import torch
import torch.nn.functional as F

from freetoken.env import ENV
from freetoken.utils import init_logger

logger = init_logger(__name__)

W4_GROUP_SIZE = 32
DEFAULT_CTX_ROWS = 2048
DEFAULT_SPECIAL_TAIL = 256
VALID_DRAFT_HEAD_MODES = ("off", "q4", "vocab_q4")
_TP_REBALANCE_CHUNK_ROWS = 4096
_TP_REBALANCE_MIN_IMBALANCE = 64

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # noqa: BLE001
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


def draft_head_mode() -> str:
    """Resolve ``FREETOKEN_DFLASH_DRAFT_HEAD`` (``vocab_q4`` | ``q4`` | ``off``, default ``vocab_q4``)."""
    raw = os.getenv("FREETOKEN_DFLASH_DRAFT_HEAD")
    if raw is None or not raw.strip():
        raw = str(ENV.DFLASH_DRAFT_HEAD.value or "vocab_q4")
    mode = raw.strip().lower()
    if mode in ("0", "false", "no", "none", ""):
        return "off"
    if mode not in VALID_DRAFT_HEAD_MODES:
        raise ValueError(
            f"FREETOKEN_DFLASH_DRAFT_HEAD must be one of {VALID_DRAFT_HEAD_MODES}, got {raw!r}"
        )
    return mode


def draft_vocab_path() -> str:
    raw = os.getenv("FREETOKEN_DFLASH_VOCAB_PATH")
    if raw is not None:
        return raw.strip()
    return str(ENV.DFLASH_VOCAB_PATH.value or "").strip()


def draft_vocab_size() -> int:
    raw = os.getenv("FREETOKEN_DFLASH_VOCAB_SIZE")
    if raw is not None and raw.strip():
        return int(raw.strip())
    return int(ENV.DFLASH_VOCAB_SIZE.value)


# ---------------------------------------------------------------------- W4A16 g32 quantization


def quantize_w4_g32(
    w: torch.Tensor, group_size: int = W4_GROUP_SIZE, *, chunk_rows: int = 16384
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric 4-bit group-32 quantization of ``w [N, K]`` into ``(packed_u8 [N, K//2], scale_f16 [N, K//g])``.

    Each weight is quantized into signed ``[-8, 7]`` and biased by ``+8`` to unsigned ``[0, 15]``
    (``uint4b8``). Even columns occupy the low nibble, odd columns the high nibble.
    Quantizes in row chunks so peak temporary VRAM during load stays small.
    """
    assert w.ndim == 2 and w.shape[1] % group_size == 0 and group_size % 2 == 0, (
        w.shape,
        group_size,
    )
    n, k = w.shape
    num_groups = k // group_size
    packed = torch.empty((n, k // 2), dtype=torch.uint8, device=w.device)
    scales = torch.empty((n, num_groups), dtype=torch.float16, device=w.device)
    for r0 in range(0, n, chunk_rows):
        r1 = min(r0 + chunk_rows, n)
        wf = w[r0:r1].float().view(r1 - r0, num_groups, group_size)
        amax = wf.abs().amax(dim=-1)
        sc_f32 = (amax / 7.0).clamp(min=1e-8, max=65504.0)
        sc_f16 = sc_f32.to(torch.float16)
        inv = 1.0 / sc_f16.float().clamp(min=1e-8)
        q_signed = torch.round(wf * inv.unsqueeze(-1)).clamp_(-8.0, 7.0)
        q_signed = torch.where(
            (amax == 0).unsqueeze(-1), torch.zeros_like(q_signed), q_signed
        )
        u4 = (q_signed.to(torch.int16) + 8).to(torch.uint8).view(r1 - r0, k)
        packed[r0:r1] = u4[:, 0::2] | (u4[:, 1::2] << 4)
        scales[r0:r1] = sc_f16
    return packed.contiguous(), scales.contiguous()


def dequantize_w4_g32(
    packed_u8: torch.Tensor,
    scales_f16: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Reference reconstruction of ``quantize_w4_g32`` to ``[N, K]``."""
    n, half_k = packed_u8.shape
    k = half_k * 2
    num_groups = scales_f16.shape[1]
    group_size = k // num_groups
    lo = (packed_u8 & 0x0F).to(torch.int16) - 8
    hi = ((packed_u8 >> 4) & 0x0F).to(torch.int16) - 8
    q = torch.stack([lo, hi], dim=-1).view(n, num_groups, group_size).float()
    return (q * scales_f16.float().unsqueeze(-1)).view(n, k).to(out_dtype)


if _HAS_TRITON:

    @triton.jit
    def _w4a16_g32_gemv_kernel(
        x_ptr,
        qw_ptr,  # [N, K//2] uint8 (low nibble = even k, high nibble = odd k)
        sc_ptr,  # [N, K//GROUP_SIZE] fp16
        y_ptr,
        N,
        K,
        stride_wn,
        stride_wk,
        stride_sn,
        stride_sg,
        GROUP_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask_n = offs_n < N
        w_row = qw_ptr + offs_n[:, None] * stride_wn
        s_row = sc_ptr + offs_n[:, None] * stride_sn
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        HALF_K: tl.constexpr = BLOCK_K // 2
        HALF_G: tl.constexpr = GROUP_SIZE // 2
        NUM_G: tl.constexpr = BLOCK_K // GROUP_SIZE

        for k0 in range(0, K, BLOCK_K):
            offs_half = (k0 // 2) + tl.arange(0, HALF_K)
            mask_half = (offs_half * 2) < K
            x_even = tl.load(x_ptr + offs_half * 2, mask=mask_half, other=0.0).to(
                tl.float32
            )
            x_odd = tl.load(
                x_ptr + offs_half * 2 + 1, mask=(offs_half * 2 + 1) < K, other=0.0
            ).to(tl.float32)
            packed = tl.load(
                w_row + offs_half[None, :] * stride_wk,
                mask=mask_n[:, None] & mask_half[None, :],
                other=0x88,
            )
            w_even = ((packed & 0x0F).to(tl.int32) - 8).to(tl.float32)
            w_odd = (((packed >> 4) & 0x0F).to(tl.int32) - 8).to(tl.float32)
            pair_dot = w_even * x_even[None, :] + w_odd * x_odd[None, :]
            pair_g = tl.reshape(pair_dot, (BLOCK_N, NUM_G, HALF_G))
            grp_dot = tl.sum(pair_g, axis=2)

            offs_g = (k0 // GROUP_SIZE) + tl.arange(0, NUM_G)
            mask_g = (offs_g * GROUP_SIZE) < K
            sc = tl.load(
                s_row + offs_g[None, :] * stride_sg,
                mask=mask_n[:, None] & mask_g[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(grp_dot * sc, axis=1)

        tl.store(y_ptr + offs_n, acc.to(y_ptr.dtype.element_ty), mask=mask_n)

    @triton.jit
    def _w4a16_g32_gemm_kernel(
        x_ptr,
        qw_ptr,
        sc_ptr,
        y_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_sn,
        stride_sg,
        stride_ym,
        stride_yn,
        GROUP_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask_m = offs_m < M
        mask_n = offs_n < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        NUM_G: tl.constexpr = BLOCK_K // GROUP_SIZE
        HALF_G: tl.constexpr = GROUP_SIZE // 2

        for k0 in range(0, K, BLOCK_K):
            for g_sub in tl.static_range(0, NUM_G):
                gk = k0 + g_sub * GROUP_SIZE
                offs_h = (gk // 2) + tl.arange(0, HALF_G)
                mask_h = (offs_h * 2) < K
                a_even = tl.load(
                    x_ptr
                    + offs_m[:, None] * stride_xm
                    + (offs_h * 2)[None, :] * stride_xk,
                    mask=mask_m[:, None] & mask_h[None, :],
                    other=0.0,
                )
                a_odd = tl.load(
                    x_ptr
                    + offs_m[:, None] * stride_xm
                    + (offs_h * 2 + 1)[None, :] * stride_xk,
                    mask=mask_m[:, None] & ((offs_h * 2 + 1)[None, :] < K),
                    other=0.0,
                )
                packed = tl.load(
                    qw_ptr + offs_n[None, :] * stride_wn + offs_h[:, None] * stride_wk,
                    mask=mask_h[:, None] & mask_n[None, :],
                    other=0x88,
                )
                g_idx = gk // GROUP_SIZE
                sc = tl.load(
                    sc_ptr + offs_n * stride_sn + g_idx * stride_sg,
                    mask=mask_n & (gk < K),
                    other=0.0,
                ).to(tl.float32)
                w_even = (
                    ((packed & 0x0F).to(tl.int32) - 8).to(tl.float32) * sc[None, :]
                ).to(a_even.dtype)
                w_odd = (
                    (((packed >> 4) & 0x0F).to(tl.int32) - 8).to(tl.float32)
                    * sc[None, :]
                ).to(a_odd.dtype)
                acc += tl.dot(a_even, w_even, allow_tf32=False)
                acc += tl.dot(a_odd, w_odd, allow_tf32=False)

        tl.store(
            y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn,
            acc.to(y_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_n[None, :],
        )


def w4a16_g32_triton_linear(
    x2: torch.Tensor,
    packed_u8: torch.Tensor,
    scales_f16: torch.Tensor,
    out_dtype: torch.dtype,
    group_size: int = W4_GROUP_SIZE,
) -> torch.Tensor:
    """CUDA-graph-safe Triton W4A16 ``uint4b8`` g32 GEMM/GEMV."""
    m, k = x2.shape
    n = packed_u8.shape[0]
    y = torch.empty((m, n), dtype=out_dtype, device=x2.device)
    if m == 0 or n == 0:
        return y
    if m == 1:
        block_n = 4
        block_k = min(max(group_size, triton.next_power_of_2(k)), 1024)
        _w4a16_g32_gemv_kernel[(triton.cdiv(n, block_n),)](
            x2,
            packed_u8,
            scales_f16,
            y,
            n,
            k,
            packed_u8.stride(0),
            packed_u8.stride(1),
            scales_f16.stride(0),
            scales_f16.stride(1),
            GROUP_SIZE=group_size,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=4,
        )
        return y
    if m <= 16:
        block_m, block_n, block_k, warps, stages = 16, 64, 64, 4, 3
    elif m <= 32:
        block_m, block_n, block_k, warps, stages = 32, 128, 64, 4, 3
    else:
        block_m, block_n, block_k, warps, stages = 64, 128, 64, 8, 3
    grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n))
    _w4a16_g32_gemm_kernel[grid](
        x2,
        packed_u8,
        scales_f16,
        y,
        m,
        n,
        k,
        x2.stride(0),
        x2.stride(1),
        packed_u8.stride(0),
        packed_u8.stride(1),
        scales_f16.stride(0),
        scales_f16.stride(1),
        y.stride(0),
        y.stride(1),
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=warps,
        num_stages=stages,
    )
    return y


def _try_pack_marlin_u4b8(
    packed_u8: torch.Tensor,
    scales_f16: torch.Tensor,
    act_dtype: torch.dtype,
    group_size: int = W4_GROUP_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int] | None:
    """Attempt to repack ``packed_u8 [N, K//2]`` + ``scales_f16 [N, K//32]`` into vLLM Marlin ``uint4b8``."""
    if not packed_u8.is_cuda or packed_u8.ndim != 2 or packed_u8.numel() == 0:
        return None
    n, half_k = packed_u8.shape
    k = half_k * 2
    if k % 64 != 0 or k % 8 != 0:
        return None
    scale_dtype = (
        act_dtype if act_dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
    )
    try:
        from vllm import _custom_ops as ops
        from vllm.model_executor.layers.quantization.utils import marlin_utils
        from vllm.model_executor.layers.quantization.utils.marlin_utils import (
            apply_gptq_marlin_linear,
            marlin_permute_scales,
        )
        from vllm.scalar_type import scalar_types

        from freetoken.layers.int8_g32 import (
            _call_gptq_marlin_linear,
            _call_gptq_marlin_repack,
            _shared_marlin_workspace,
        )
    except Exception:  # noqa: BLE001
        return None

    if not hasattr(scalar_types, "uint4b8"):
        return None

    padded_n = ((n + 63) // 64) * 64
    if k % 128 != 0 and padded_n % 256 != 0:
        padded_n = ((n + 255) // 256) * 256

    dev_idx = (
        torch.cuda.current_device()
        if packed_u8.device.index is None
        else int(packed_u8.device.index)
    )
    try:
        if hasattr(marlin_utils, "check_marlin_supported"):
            cap = torch.cuda.get_device_capability(dev_idx)
            cap_int = cap[0] * 10 + cap[1]
            if not marlin_utils.check_marlin_supported(
                quant_type=scalar_types.uint4b8,
                group_size=group_size,
                has_zp=False,
                device_capability=cap_int,
            ):
                return None
    except Exception:  # noqa: BLE001
        pass

    if padded_n != n:
        pad_rows = padded_n - n
        qw_use = F.pad(packed_u8, (0, 0, 0, pad_rows), value=0x88)
        sc_use = F.pad(scales_f16, (0, 0, 0, pad_rows), value=0.0)
    else:
        qw_use = packed_u8
        sc_use = scales_f16

    # Unpack nibbles along K and repack 8 u4 values along K into int32 [K // 8, padded_n].
    lo = (qw_use & 0x0F).to(torch.int32)
    hi = ((qw_use >> 4) & 0x0F).to(torch.int32)
    u4_nk = torch.stack([lo, hi], dim=-1).view(padded_n, k)
    u4_kn = u4_nk.t().contiguous().view(k // 8, 8, padded_n)
    packed_i32 = torch.zeros(
        (k // 8, padded_n), dtype=torch.int32, device=packed_u8.device
    )
    for b in range(8):
        packed_i32 |= u4_kn[:, b, :] << (4 * b)
    packed_i32 = packed_i32.contiguous()
    del lo, hi, u4_nk, u4_kn

    try:
        with torch.cuda.device(packed_u8.device):
            empty_i32 = torch.empty(0, dtype=torch.int, device=packed_u8.device)
            marlin_qw = _call_gptq_marlin_repack(
                ops.gptq_marlin_repack,
                b_q_weight=packed_i32,
                perm=empty_i32,
                size_k=k,
                size_n=padded_n,
                num_bits=4,
            )
            marlin_sc = marlin_permute_scales(
                sc_use.to(scale_dtype).t().contiguous(),
                size_k=k,
                size_n=padded_n,
                group_size=group_size,
            )
            workspace = _shared_marlin_workspace(dev_idx)
            probe_x = torch.zeros((1, k), dtype=scale_dtype, device=packed_u8.device)
            _ = _call_gptq_marlin_linear(
                apply_gptq_marlin_linear,
                input_t=probe_x,
                weight=marlin_qw,
                weight_scale=marlin_sc,
                empty_i32=empty_i32,
                workspace=workspace,
                w_type=scalar_types.uint4b8,
                output_size_per_partition=padded_n,
                input_size_per_partition=k,
            )
    except Exception:  # noqa: BLE001
        return None
    return marlin_qw, marlin_sc, workspace, empty_i32, padded_n


def w4a16_g32_linear(
    x: torch.Tensor,
    packed_u8: torch.Tensor,
    scales_f16: torch.Tensor,
    out_dtype: torch.dtype | None = None,
    group_size: int = W4_GROUP_SIZE,
) -> torch.Tensor:
    """Evaluate ``x @ dequant_w4(packed_u8, scales_f16)^T`` on CPU or CUDA."""
    out_dtype = x.dtype if out_dtype is None else out_dtype
    *lead, k = x.shape
    x2 = x.reshape(-1, k).contiguous()
    if not x2.is_cuda or not _HAS_TRITON:
        w = dequantize_w4_g32(packed_u8, scales_f16, out_dtype=torch.float32)
        return F.linear(x2.float(), w).to(out_dtype).reshape(*lead, packed_u8.shape[0])
    return w4a16_g32_triton_linear(
        x2, packed_u8, scales_f16, out_dtype, group_size=group_size
    ).reshape(*lead, packed_u8.shape[0])


# ---------------------------------------------------------------------- static & dynamic vocab map


def load_static_vocab_ids(
    vocab_size: int,
    *,
    path: str = "",
    target_size: int = 106496,
    special_tail: int = DEFAULT_SPECIAL_TAIL,
) -> list[int]:
    """Load or synthesize the sorted unique static draft vocabulary token IDs in ``[0, vocab_size)``.

    When ``path`` is provided, supports raw int32 ``.bin`` (PolyStrata ``draft_vocab.bin``),
    JSON list of ints, or newline-delimited integers. When empty, keeps the first
    ``target_size - special_tail`` BPE frequency-ordered tokens plus the final ``special_tail``
    special/control tokens.
    """
    if path:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(
                f"FREETOKEN_DFLASH_VOCAB_PATH does not exist: {path}"
            )
        if p.suffix == ".bin":
            raw = p.read_bytes()
            if len(raw) % 4 != 0:
                raise ValueError(
                    f"{path}: binary vocab file size must be a multiple of 4"
                )
            count = len(raw) // 4
            ids = list(struct.unpack(f"<{count}i", raw))
        elif p.suffix == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "token_ids" in data:
                data = data["token_ids"]
            ids = [int(v) for v in data]
        else:
            ids = [
                int(tok) for tok in p.read_text(encoding="utf-8").split() if tok.strip()
            ]
        valid = sorted({i for i in ids if 0 <= i < vocab_size})
        if not valid:
            raise ValueError(
                f"{path}: contains no valid token ids in [0, {vocab_size})"
            )
        return valid

    if target_size <= 0 or target_size >= vocab_size:
        return list(range(vocab_size))
    tail = min(special_tail, vocab_size, max(0, target_size // 8))
    head_n = max(1, target_size - tail)
    ids_set = set(range(min(head_n, vocab_size)))
    if tail > 0:
        ids_set.update(range(max(0, vocab_size - tail), vocab_size))
    return sorted(ids_set)


def plan_balanced_tp_vocab(
    global_ids: Sequence[int],
    tp_size: int,
    shard_size: int,
) -> tuple[
    list[list[int]],
    list[list[int]],
    list[list[tuple[int, int, int]]],
    list[list[int]],
]:
    """Plan an exact load-balanced partition of ``global_ids`` across ``tp_size`` ranks.

    Static BPE-prefix vocabularies (e.g. ``[0..106239] + [248064..248319]``) cluster nearly
    all rows on TP rank 0 under contiguous ``ParallelLMHead`` sharding (106,240 vs 256 on
    Qwen3.8 TP=2). This planner keeps up to ``ceil(len(global_ids) / tp_size)`` locally owned
    rows on each rank and assigns surplus rows from overloaded ranks to underloaded ranks so
    every rank executes the same draft-head GEMM and top-k workload.

    Returns ``(keep, surplus, recv, assigned)`` per rank, where each entry of ``recv[r]`` is
    ``(src_rank, index_in_src_surplus, global_token_id)`` and ``assigned[r]`` is the exact
    ordered global token IDs rank ``r`` will hold.
    """
    assert tp_size >= 1 and shard_size >= 1
    owned_by: list[list[int]] = [[] for _ in range(tp_size)]
    for raw_t in global_ids:
        tid = int(raw_t)
        owner = min(max(0, tid // shard_size), tp_size - 1)
        owned_by[owner].append(tid)

    base_q, rem = divmod(len(global_ids), tp_size)
    target_counts = [base_q + (1 if r < rem else 0) for r in range(tp_size)]

    keep = [owned_by[r][: target_counts[r]] for r in range(tp_size)]
    surplus = [owned_by[r][target_counts[r] :] for r in range(tp_size)]
    pool: list[tuple[int, int, int]] = [
        (src_r, idx, tid)
        for src_r in range(tp_size)
        for idx, tid in enumerate(surplus[src_r])
    ]

    recv: list[list[tuple[int, int, int]]] = [[] for _ in range(tp_size)]
    cursor = 0
    for r in range(tp_size):
        deficit = target_counts[r] - len(keep[r])
        if deficit > 0:
            recv[r] = pool[cursor : cursor + deficit]
            cursor += deficit

    assigned = [keep[r] + [tid for _, _, tid in recv[r]] for r in range(tp_size)]
    return keep, surplus, recv, assigned


def _quantize_and_rebalance_vocab_tp(
    *,
    local_w: torch.Tensor,
    start: int,
    tp_rank: int,
    tp_size: int,
    shard_size: int,
    global_list: list[int],
    comm,
    group_size: int = W4_GROUP_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Quantize local static rows and rebalance surplus quantized rows across TP ranks.

    Returns ``(packed_u8, scales_f16, base_global_ids)`` if rebalancing ran, or ``None``
    when the static vocab is already balanced across TP ranks.
    """
    if tp_size <= 1 or comm is None or len(global_list) < tp_size:
        return None
    keep, surplus, recv, assigned = plan_balanced_tp_vocab(
        global_list, tp_size, shard_size
    )
    max_surplus = max((len(s) for s in surplus), default=0)
    per_rank = max(1, len(global_list) // tp_size)
    if max_surplus == 0 or (
        max_surplus <= _TP_REBALANCE_MIN_IMBALANCE and max_surplus * 4 <= per_rank
    ):
        return None

    dev = local_w.device
    k = int(local_w.shape[1])
    half_k = k // 2
    num_groups = k // group_size
    scale_bytes = num_groups * 2
    row_bytes = half_k + scale_bytes

    my_keep = keep[tp_rank]
    if my_keep:
        keep_idx = torch.tensor(
            [t - start for t in my_keep], dtype=torch.int64, device=dev
        )
        keep_qw, keep_sc = quantize_w4_g32(
            local_w.index_select(0, keep_idx), group_size=group_size
        )
    else:
        keep_qw = torch.empty((0, half_k), dtype=torch.uint8, device=dev)
        keep_sc = torch.empty((0, num_groups), dtype=torch.float16, device=dev)

    my_surplus = surplus[tp_rank]
    if my_surplus:
        sur_idx = torch.tensor(
            [t - start for t in my_surplus], dtype=torch.int64, device=dev
        )
        sur_qw, sur_sc = quantize_w4_g32(
            local_w.index_select(0, sur_idx), group_size=group_size
        )
        surplus_blob = torch.cat([sur_qw, sur_sc.view(torch.uint8)], dim=1).contiguous()
        del sur_qw, sur_sc
    else:
        surplus_blob = torch.empty((0, row_bytes), dtype=torch.uint8, device=dev)

    my_recv = recv[tp_rank]
    recv_blob = torch.empty((len(my_recv), row_bytes), dtype=torch.uint8, device=dev)
    # Pre-group receive indices by chunk index for O(1) lookup inside the chunk loop.
    recv_by_chunk: dict[int, list[tuple[int, int, int]]] = {}
    for dst_pos, (src_r, s_idx, _tid) in enumerate(my_recv):
        chunk_id = s_idx // _TP_REBALANCE_CHUNK_ROWS
        recv_by_chunk.setdefault(chunk_id, []).append(
            (dst_pos, src_r, s_idx - chunk_id * _TP_REBALANCE_CHUNK_ROWS)
        )

    for chunk_id, off in enumerate(range(0, max_surplus, _TP_REBALANCE_CHUNK_ROWS)):
        c_len = min(_TP_REBALANCE_CHUNK_ROWS, max_surplus - off)
        send_buf = torch.zeros((c_len, row_bytes), dtype=torch.uint8, device=dev)
        avail = max(0, min(surplus_blob.shape[0] - off, c_len))
        if avail > 0:
            send_buf[:avail].copy_(surplus_blob[off : off + avail])
        gathered = comm.all_gather(send_buf).view(tp_size * c_len, row_bytes)
        want = recv_by_chunk.get(chunk_id)
        if want:
            dst_idx = torch.tensor([w[0] for w in want], dtype=torch.int64, device=dev)
            src_idx = torch.tensor(
                [w[1] * c_len + w[2] for w in want], dtype=torch.int64, device=dev
            )
            recv_blob.index_copy_(0, dst_idx, gathered.index_select(0, src_idx))

    del surplus_blob
    if len(my_recv) > 0:
        recv_qw = recv_blob[:, :half_k].contiguous()
        recv_sc = recv_blob[:, half_k:].contiguous().view(torch.float16)
        packed_u8 = (
            torch.cat([keep_qw, recv_qw], dim=0).contiguous()
            if keep_qw.shape[0] > 0
            else recv_qw
        )
        scales_f16 = (
            torch.cat([keep_sc, recv_sc], dim=0).contiguous()
            if keep_sc.shape[0] > 0
            else recv_sc
        )
    else:
        packed_u8 = keep_qw
        scales_f16 = keep_sc
    del recv_blob, keep_qw, keep_sc

    base_global_ids = torch.tensor(assigned[tp_rank], dtype=torch.int64, device=dev)
    return packed_u8, scales_f16, base_global_ids


class DynamicDraftVocabMap:
    """Host-side ring tracker for unlisted prompt/context tokens within one TP vocab shard.

    Mirrors basalt ``Dflash2CtxRows``: tokens already in ``base_ids`` or currently resident in
    the fixed-size context ring are O(1) no-ops; new unlisted tokens in ``[vocab_start, vocab_start + vocab_count)``
    claim the next circular ring slot and emit ``(slot, local_row, global_id)`` updates for async GPU staging.
    """

    def __init__(
        self,
        *,
        vocab_start: int,
        vocab_count: int,
        base_global_ids: Sequence[int],
        ctx_capacity: int = DEFAULT_CTX_ROWS,
    ) -> None:
        self.vocab_start = int(vocab_start)
        self.vocab_end = self.vocab_start + int(vocab_count)
        self.base_set = frozenset(
            int(t)
            for t in base_global_ids
            if self.vocab_start <= int(t) < self.vocab_end
        )
        self.ctx_capacity = max(0, int(ctx_capacity))
        self._slot_to_id: list[int] = [-1] * self.ctx_capacity
        self._id_to_slot: dict[int, int] = {}
        self._cursor = 0

    def reset_context(self) -> None:
        self._slot_to_id = [-1] * self.ctx_capacity
        self._id_to_slot.clear()
        self._cursor = 0

    @property
    def active_context_count(self) -> int:
        return len(self._id_to_slot)

    def note_tokens(self, token_ids: Iterable[int]) -> list[tuple[int, int, int]]:
        """Record candidate tokens; returns ``[(ctx_slot, local_row, global_id), ...]`` to stage on GPU."""
        if self.ctx_capacity <= 0:
            return []
        updates: list[tuple[int, int, int]] = []
        v0, v1 = self.vocab_start, self.vocab_end
        base_set = self.base_set
        id_to_slot = self._id_to_slot
        slot_to_id = self._slot_to_id
        cap = self.ctx_capacity
        for raw in token_ids:
            tid = int(raw)
            if tid < v0 or tid >= v1 or tid in base_set or tid in id_to_slot:
                continue
            slot = self._cursor
            self._cursor = (slot + 1) % cap
            old = slot_to_id[slot]
            if old >= 0:
                id_to_slot.pop(old, None)
            slot_to_id[slot] = tid
            id_to_slot[tid] = slot
            updates.append((slot, tid - v0, tid))
        return updates


# ---------------------------------------------------------------------- target weight extraction


def _extract_local_lm_head_weights(
    lm_head, *, dtype: torch.dtype
) -> torch.Tensor | None:
    """Read-only extraction of the local vocab-shard weight ``[count, H]`` as dense ``dtype``.

    Supports untied BF16/FP16 ``ParallelLMHead``, tied dense embeddings, ``Fp8ParallelLMHead``,
    and ``Int8G32ParallelLMHead`` without mutating the target head. Returns ``None`` if the
    target head is an opaque quantized format (e.g. GGUF/DF11/repacked Marlin with empty raw weight).
    """
    _, count = lm_head.vocab_range
    if getattr(lm_head, "tied_embedding", None) is not None:
        emb = lm_head.tied_embedding
        w = getattr(emb, "weight", None)
        if (
            isinstance(w, torch.Tensor)
            and w.ndim == 2
            and w.shape[0] >= count
            and w.dtype in (torch.bfloat16, torch.float16, torch.float32)
        ):
            return w[:count].to(dtype=dtype)
        return None

    w = getattr(lm_head, "weight", None)
    if not isinstance(w, torch.Tensor) or w.ndim != 2 or w.shape[0] < count:
        return None
    if w.dtype in (torch.bfloat16, torch.float16, torch.float32):
        return w[:count].to(dtype=dtype)
    if w.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        sc = getattr(lm_head, "weight_scale", None)
        if sc is None or sc.dtype == torch.uint8:
            return None
        w_slice = w[:count]
        if sc.ndim == 0:
            return (w_slice.float() * sc.float()).to(dtype=dtype)
        if sc.ndim == 1 and sc.shape[0] >= count:
            return (w_slice.float() * sc[:count].float().unsqueeze(1)).to(dtype=dtype)
        if (
            sc.ndim == 2
            and sc.shape[0] >= count
            and sc.shape[1] in (1, w_slice.shape[1])
        ):
            return (w_slice.float() * sc[:count].float()).to(dtype=dtype)
        return None
    if w.dtype == torch.int8:
        sc = getattr(lm_head, "weight_scale", None)
        if sc is not None and sc.ndim == 2 and sc.shape[0] >= count:
            from freetoken.layers.int8_g32 import dequantize_int8_g32

            return dequantize_int8_g32(w[:count], sc[:count], out_dtype=dtype)
    return None


def _extract_target_rows_bf16(
    lm_head, local_rows: torch.Tensor, *, dtype: torch.dtype
) -> torch.Tensor | None:
    """Fetch a small subset of rows ``[m, H]`` from the target ``lm_head`` without materializing the full table."""
    if getattr(lm_head, "tied_embedding", None) is not None:
        w = getattr(lm_head.tied_embedding, "weight", None)
        if (
            isinstance(w, torch.Tensor)
            and w.ndim == 2
            and w.dtype
            in (
                torch.bfloat16,
                torch.float16,
                torch.float32,
            )
        ):
            return w.index_select(0, local_rows).to(dtype=dtype)
        return None
    w = getattr(lm_head, "weight", None)
    if not isinstance(w, torch.Tensor) or w.ndim != 2:
        return None
    sub = w.index_select(0, local_rows)
    if sub.dtype in (torch.bfloat16, torch.float16, torch.float32):
        return sub.to(dtype=dtype)
    if sub.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        sc = getattr(lm_head, "weight_scale", None)
        if sc is None or sc.dtype == torch.uint8:
            return None
        if sc.ndim == 0:
            return (sub.float() * sc.float()).to(dtype=dtype)
        s_sub = sc.index_select(0, local_rows).float()
        if s_sub.ndim == 1:
            s_sub = s_sub.unsqueeze(1)
        elif s_sub.ndim != 2 or s_sub.shape[1] not in (1, sub.shape[1]):
            return None
        return (sub.float() * s_sub).to(dtype=dtype)
    if sub.dtype == torch.int8:
        sc = getattr(lm_head, "weight_scale", None)
        if sc is not None and sc.ndim == 2:
            from freetoken.layers.int8_g32 import dequantize_int8_g32

            return dequantize_int8_g32(
                sub, sc.index_select(0, local_rows), out_dtype=dtype
            )
    return None


# ---------------------------------------------------------------------- compressed draft head


class DFlashCompressedDraftHead:
    """4-bit W4A16 (``q4``) or vocab-compressed + 1,024-row context ring (``vocab_q4``) draft head.

    CUDA-graph safe: every device buffer read by ``local_top_k`` has fixed shape and address;
    dynamic context rows are updated in place before graph replay.
    """

    def __init__(
        self,
        *,
        mode: str,
        target_lm_head,
        packed_u8: torch.Tensor,
        scales_f16: torch.Tensor,
        base_global_ids: torch.Tensor,
        marlin_pack: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]
        | None,
        act_dtype: torch.dtype,
        vocab_map: DynamicDraftVocabMap | None,
        ctx_capacity: int,
    ) -> None:
        self.mode = mode
        self._target_lm_head = target_lm_head
        self.act_dtype = act_dtype
        self.device = base_global_ids.device
        self.hidden_size = int(target_lm_head.embedding_dim)
        self.n_base = int(base_global_ids.numel())
        self.base_global_ids = base_global_ids  # [n_base] int64 on device
        self._marlin_pack = marlin_pack
        self._marlin_fns = None
        if marlin_pack is not None:
            from vllm.model_executor.layers.quantization.utils.marlin_utils import (
                apply_gptq_marlin_linear,
            )
            from vllm.scalar_type import scalar_types

            from freetoken.layers.int8_g32 import _call_gptq_marlin_linear

            self._marlin_fns = (
                apply_gptq_marlin_linear,
                scalar_types.uint4b8,
                _call_gptq_marlin_linear,
            )
            self.packed_u8 = torch.empty(0, dtype=torch.uint8, device=self.device)
            self.scales_f16 = torch.empty(0, dtype=torch.float16, device=self.device)
        else:
            self.packed_u8 = packed_u8
            self.scales_f16 = scales_f16
        self.vocab_map = vocab_map
        self.ctx_capacity = ctx_capacity if vocab_map is not None else 0
        self._note_cap = 0
        self._note_host: list[torch.Tensor] | None = None
        self._note_dev: torch.Tensor | None = None
        self._note_parity = 0
        if self.ctx_capacity > 0:
            self.ctx_weights = torch.zeros(
                (self.ctx_capacity, self.hidden_size),
                dtype=act_dtype,
                device=self.device,
            )
            self.ctx_global_ids = torch.zeros(
                (self.ctx_capacity,), dtype=torch.int64, device=self.device
            )
            self.ctx_valid = torch.zeros(
                (self.ctx_capacity,), dtype=torch.bool, device=self.device
            )
        else:
            self.ctx_weights = None
            self.ctx_global_ids = None
            self.ctx_valid = None

    @property
    def backend_name(self) -> str:
        if self._marlin_pack is not None:
            return "marlin_u4b8"
        if self.device.type == "cuda" and _HAS_TRITON:
            return "triton_w4a16"
        return "cpu_w4a16"

    @property
    def nbytes(self) -> int:
        total = self.base_global_ids.nbytes
        if self._marlin_pack is not None:
            total += self._marlin_pack[0].nbytes + self._marlin_pack[1].nbytes
        else:
            total += self.packed_u8.nbytes + self.scales_f16.nbytes
        if self.ctx_weights is not None:
            total += (
                self.ctx_weights.nbytes
                + self.ctx_global_ids.nbytes
                + self.ctx_valid.nbytes
            )
        return total

    @classmethod
    def build_from_lm_head(
        cls,
        target_lm_head,
        *,
        mode: str | None = None,
        vocab_path: str | None = None,
        vocab_size_target: int | None = None,
        ctx_rows: int = DEFAULT_CTX_ROWS,
        dtype: torch.dtype = torch.bfloat16,
        comm=None,
    ) -> DFlashCompressedDraftHead | None:
        """Build an online-quantized draft head from ``target_lm_head`` without modifying it."""
        mode = draft_head_mode() if mode is None else mode
        if mode == "off":
            return None
        if target_lm_head.embedding_dim % W4_GROUP_SIZE != 0:
            logger.warning(
                "FREETOKEN_DFLASH_DRAFT_HEAD=%s skipped: hidden_size=%d not divisible by %d",
                mode,
                target_lm_head.embedding_dim,
                W4_GROUP_SIZE,
            )
            return None
        if getattr(target_lm_head, "bias", None) is not None:
            logger.warning(
                "FREETOKEN_DFLASH_DRAFT_HEAD=%s skipped: target lm_head has bias", mode
            )
            return None

        local_w = _extract_local_lm_head_weights(target_lm_head, dtype=dtype)
        if local_w is None:
            logger.warning(
                "FREETOKEN_DFLASH_DRAFT_HEAD=%s skipped: target lm_head weights are not extractable",
                mode,
            )
            return None

        dev = local_w.device
        start, count = target_lm_head.vocab_range
        vocab_map: DynamicDraftVocabMap | None = None
        ctx_cap = 0
        packed_u8: torch.Tensor
        scales_f16: torch.Tensor

        if mode == "q4":
            base_global_ids = torch.arange(
                start, start + count, dtype=torch.int64, device=dev
            )
            packed_u8, scales_f16 = quantize_w4_g32(local_w, group_size=W4_GROUP_SIZE)
        else:
            assert mode == "vocab_q4"
            vpath = draft_vocab_path() if vocab_path is None else vocab_path
            vsize = (
                draft_vocab_size() if vocab_size_target is None else vocab_size_target
            )
            global_list = load_static_vocab_ids(
                target_lm_head.num_embeddings, path=vpath, target_size=vsize
            )
            tp_size = int(getattr(target_lm_head, "tp_size", 1))
            shard_size = int(getattr(target_lm_head, "num_embeddings_tp", count))
            tp_rank = start // shard_size if shard_size > 0 else 0
            rebalanced = _quantize_and_rebalance_vocab_tp(
                local_w=local_w,
                start=start,
                tp_rank=tp_rank,
                tp_size=tp_size,
                shard_size=shard_size,
                global_list=global_list,
                comm=comm,
                group_size=W4_GROUP_SIZE,
            )
            local_static_ids = [t for t in global_list if start <= t < start + count]
            if rebalanced is not None:
                packed_u8, scales_f16, base_global_ids = rebalanced
                map_base_ids: Sequence[int] = global_list
            else:
                shard_ids = local_static_ids if local_static_ids else [start]
                base_global_ids = torch.tensor(shard_ids, dtype=torch.int64, device=dev)
                local_idx = base_global_ids - start
                w_sub = local_w.index_select(0, local_idx)
                packed_u8, scales_f16 = quantize_w4_g32(w_sub, group_size=W4_GROUP_SIZE)
                del w_sub
                map_base_ids = shard_ids

            per_rank_ctx = max(1, (ctx_rows + tp_size - 1) // tp_size)
            unlisted = max(0, count - len(local_static_ids))
            ctx_cap = min(per_rank_ctx, unlisted) if unlisted > 0 else 0
            if ctx_cap > 0:
                vocab_map = DynamicDraftVocabMap(
                    vocab_start=start,
                    vocab_count=count,
                    base_global_ids=map_base_ids,
                    ctx_capacity=ctx_cap,
                )

        del local_w
        marlin_pack = _try_pack_marlin_u4b8(
            packed_u8, scales_f16, dtype, group_size=W4_GROUP_SIZE
        )
        head = cls(
            mode=mode,
            target_lm_head=target_lm_head,
            packed_u8=packed_u8,
            scales_f16=scales_f16,
            base_global_ids=base_global_ids,
            marlin_pack=marlin_pack,
            act_dtype=dtype,
            vocab_map=vocab_map,
            ctx_capacity=ctx_cap,
        )
        logger.info_rank0(
            "DFlash 2 draft head (%s, backend=%s): %d base rows + %d dynamic context rows (%.1f MiB/rank)",
            mode,
            head.backend_name,
            head.n_base,
            head.ctx_capacity,
            head.nbytes / (1 << 20),
        )
        return head

    def _ensure_note_bufs(self, n: int) -> None:
        if n <= self._note_cap and self._note_host is not None:
            return
        cap = max(n, self._note_cap * 2, 64)
        pin = self.device.type == "cuda"
        self._note_cap = cap
        self._note_host = [
            torch.empty((3, cap), dtype=torch.int64, pin_memory=pin) for _ in range(2)
        ]
        self._note_dev = torch.empty((3, cap), dtype=torch.int64, device=self.device)

    def note_tokens(self, token_ids: Iterable[int]) -> int:
        """Stage newly seen unlisted prompt/context tokens into the static GPU context buffer.

        Must be called outside CUDA graph replay (e.g. ``on_prefill`` and ``propose`` pre-replay).
        Uses double-buffered pinned host staging (non-blocking H2D) to avoid synchronous stalls.
        Returns the number of newly staged rows on this rank.
        """
        if self.vocab_map is None or self.ctx_weights is None:
            return 0
        updates = self.vocab_map.note_tokens(token_ids)
        if not updates:
            return 0
        m = len(updates)
        self._ensure_note_bufs(m)
        assert self._note_host is not None and self._note_dev is not None
        p = self._note_parity
        self._note_parity ^= 1
        h_buf = self._note_host[p][:, :m]
        h_np = h_buf.numpy()
        for i, (slot, local_row, global_id) in enumerate(updates):
            h_np[0, i] = slot
            h_np[1, i] = local_row
            h_np[2, i] = global_id
        d_buf = self._note_dev[:, :m]
        d_buf.copy_(h_buf, non_blocking=self.device.type == "cuda")
        slots = d_buf[0]
        local_rows = d_buf[1]
        global_ids = d_buf[2]
        rows_w = _extract_target_rows_bf16(
            self._target_lm_head, local_rows, dtype=self.act_dtype
        )
        if rows_w is None:
            return 0
        self.ctx_weights.index_copy_(0, slots, rows_w)
        self.ctx_global_ids.index_copy_(0, slots, global_ids)
        self.ctx_valid.index_fill_(0, slots, True)
        return m

    def _base_logits(self, x: torch.Tensor) -> torch.Tensor:
        if self._marlin_pack is not None:
            assert self._marlin_fns is not None
            apply_fn, w_type, call_fn = self._marlin_fns
            mqw, msc, ws, empty_i32, padded_n = self._marlin_pack
            x2 = x.reshape(-1, self.hidden_size).contiguous()
            y = call_fn(
                apply_fn,
                input_t=x2,
                weight=mqw,
                weight_scale=msc,
                empty_i32=empty_i32,
                workspace=ws,
                w_type=w_type,
                output_size_per_partition=padded_n,
                input_size_per_partition=self.hidden_size,
            )
            return y if padded_n == self.n_base else y[:, : self.n_base].contiguous()
        return w4a16_g32_linear(
            x,
            self.packed_u8,
            self.scales_f16,
            out_dtype=x.dtype,
            group_size=W4_GROUP_SIZE,
        )

    def local_top_k(
        self, x: torch.Tensor, k: int, top_k_fn=None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(vals [N, k] fp32, global_ids [N, k] int64)`` from this rank's compressed draft head."""
        if top_k_fn is None:
            top_k_fn = lambda t, kk: torch.topk(t, kk, dim=-1)
        n = x.shape[0]
        base_logits = self._base_logits(x)
        if not base_logits.is_contiguous():
            base_logits = base_logits.contiguous()
        k_base = min(k, self.n_base)
        vals, idx = top_k_fn(base_logits, k_base)
        vals = vals.float()
        ids = self.base_global_ids[idx.long()]
        if k_base < k:
            pad_n = k - k_base
            vals = F.pad(vals, (0, pad_n), value=float("-inf"))
            ids = F.pad(ids, (0, pad_n), value=0)

        if self.ctx_weights is not None and self.ctx_capacity > 0:
            ctx_logits = F.linear(x.to(self.ctx_weights.dtype), self.ctx_weights)
            ctx_logits = ctx_logits.masked_fill(
                ~self.ctx_valid.unsqueeze(0), float("-inf")
            )
            k_ctx = min(k, self.ctx_capacity)
            c_vals, c_idx = torch.topk(ctx_logits, k_ctx, dim=-1)
            c_ids = self.ctx_global_ids[c_idx.long()]
            all_vals = torch.cat([vals, c_vals.float()], dim=-1)
            all_ids = torch.cat([ids, c_ids], dim=-1)
            # Sort by (val desc, id asc) deterministically.
            ids_sorted, order = all_ids.sort(dim=-1)
            vals_sorted, order2 = all_vals.gather(-1, order).sort(
                dim=-1, descending=True, stable=True
            )
            return vals_sorted[:, :k].contiguous(), ids_sorted.gather(-1, order2[:, :k])

        return vals.view(n, k).contiguous(), ids.view(n, k).contiguous()
