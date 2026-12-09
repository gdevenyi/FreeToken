# SPDX-License-Identifier: Apache-2.0
"""Exact union-grouped QSA sparse prefill attention (G<=8 consecutive queries per CTA).

Consecutive prefill queries of the same request select heavily overlapping sets of
compressed blocks (~60-75% overlap across G=5..8 tokens). Grouping G consecutive rows
of a request, building the sorted union of their selected blocks with an 8-bit
per-query bitmask, and attending with per-(query, block) selection + causal masking
loads each shared K/V block once instead of G times while keeping KL=0.0 exactness.

Supports ragged multi-request prefill, all QSA KV formats (bf16/fp8/int8/nvfp4),
and fused sigmoid output_gate. Strictly sm_89 compatible.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from freetoken.env import ENV
from freetoken.kernel.triton.kv_rows import (
    kv_row_scale,
    kv_scale_args,
    kv_tile,
    kv_tile_fp4,
)
from freetoken.kvcache.format import NONE, KVFormat

# Minimum query rows to engage union-grouped prefill (tiny tails stay on split-K).
QSA_UNION_MIN_ROWS = 64
# Cap transient [ng, nb_words] int32 bitmap to 64 MiB by chunking groups on ultra-long contexts.
_QSA_UNION_MAX_BM_BYTES = 64 << 20


def union_group_shape(group_size: int) -> tuple[int, int, int, int]:
    """Return ``(G, head_tile, h_blocks, BM)`` for a given GQA ``group_size``.

    - ``group_size <= 8`` (e.g. Qwen4-35B-A3B TP=2, group_size=8): ``G=8``, ``BM=64``, ``h_blocks=1``.
    - ``9 <= group_size <= 16`` (e.g. Qwen3.8-Flash-Next TP=2, group_size=12): ``G=64//group_size`` (5), ``BM=64``, ``h_blocks=1``.
    - ``group_size > 16`` (e.g. TP=1 group_size=24): ``head_tile=8``, ``G=8``, ``BM=64``, ``h_blocks=cdiv(group_size, 8)``.
    """
    if group_size <= 8:
        g = 8
        head_tile = group_size
        h_blocks = 1
        bm = max(16, triton.next_power_of_2(g * head_tile))
        return g, head_tile, h_blocks, bm
    if group_size <= 16:
        g = 64 // group_size
        head_tile = group_size
        h_blocks = 1
        return g, head_tile, h_blocks, 64
    head_tile = 8
    h_blocks = triton.cdiv(group_size, head_tile)
    return 8, head_tile, h_blocks, 64


def qsa_union_eligible(
    num_rows: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    compress_ratio: int,
    page_size: int,
) -> bool:
    """Whether a prefill batch qualifies for exact union-grouped QSA sparse attention."""
    if not ENV.QSA_UNION_PREFILL.value:
        return False
    if num_rows < QSA_UNION_MIN_ROWS:
        return False
    if (
        compress_ratio < 2
        or (compress_ratio & (compress_ratio - 1)) != 0
        or compress_ratio > 32
    ):
        return False
    if head_dim < 16 or (head_dim & (head_dim - 1)) != 0:
        return False
    if page_size <= 0 or page_size % compress_ratio != 0:
        return False
    if num_kv_heads <= 0 or num_q_heads % num_kv_heads != 0:
        return False
    g, _, _, _ = union_group_shape(num_q_heads // num_kv_heads)
    return g >= 2


def qsa_union_group_map(
    qo_indptr_cpu: torch.Tensor,
    kv_len_cpu: torch.Tensor,
    group_rows: int,
    compress_ratio: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Partition ragged prefill rows into groups of <= ``group_rows`` rows never crossing requests.

    Returns ``(group_row0, group_nrows, group_req, group_nb, max_nb)`` on ``device`` (no GPU sync).
    """
    bounds = [int(x) for x in qo_indptr_cpu.tolist()]
    kv_lens = [int(x) for x in kv_len_cpu.tolist()]
    row0s: list[int] = []
    nrows: list[int] = []
    reqs: list[int] = []
    nbs: list[int] = []
    max_nb = 0
    for req_id, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
        if hi <= lo:
            continue
        nb = (max(kv_lens[req_id], 0) + compress_ratio - 1) // compress_ratio
        if nb > max_nb:
            max_nb = nb
        for r in range(lo, hi, group_rows):
            row0s.append(r)
            nrows.append(min(group_rows, hi - r))
            reqs.append(req_id)
            nbs.append(nb)
    packed = torch.tensor([row0s, nrows, reqs, nbs], dtype=torch.int32)
    if device.type == "cuda":
        packed = packed.pin_memory()
    packed = packed.to(device, non_blocking=True)
    return packed[0], packed[1], packed[2], packed[3], max_nb


@triton.jit
def _qsa_union_scatter_kernel(
    indices_ptr,
    group_row0_ptr,
    group_nrows_ptr,
    group_nb_ptr,
    bitmap_ptr,
    stride_indices_row,
    nb_words,
    SELECT_WIDTH: tl.constexpr,
    BLOCK_SLOTS: tl.constexpr,
    CR: tl.constexpr,
    BK: tl.constexpr,
    STRIDED_BLOCKS: tl.constexpr = True,
) -> None:
    """Scatter each group member's selected block ids into a packed uint8-per-block bitmap."""
    g = tl.program_id(0)
    j = tl.program_id(1)
    nrows = tl.load(group_nrows_ptr + g)
    if j >= nrows:
        return
    row = tl.load(group_row0_ptr + g) + j
    nb = tl.load(group_nb_ptr + g)
    if nb <= 0:
        return
    bit = 1 << j
    bm_base = bitmap_ptr + g.to(tl.int64) * nb_words
    idx_base = indices_ptr + row.to(tl.int64) * stride_indices_row

    if STRIDED_BLOCKS:
        for k0 in range(0, BLOCK_SLOTS, BK):
            ok = k0 + tl.arange(0, BK)
            col = ok * CR
            in_bounds = (ok < BLOCK_SLOTS) & (col < SELECT_WIDTH)
            tok = tl.load(idx_base + col, mask=in_bounds, other=-1)
            blk = tok // CR
            valid = in_bounds & (tok >= 0) & (blk < nb)
            bc = tl.where(valid, blk, 0)
            tl.atomic_or(
                bm_base + (bc >> 2),
                tl.where(valid, bit << ((bc & 3) * 8), 0),
                mask=valid,
            )
    else:
        for c0 in range(0, SELECT_WIDTH, BK):
            col = c0 + tl.arange(0, BK)
            in_bounds = col < SELECT_WIDTH
            tok = tl.load(idx_base + col, mask=in_bounds, other=-1)
            blk = tok // CR
            valid = in_bounds & (tok >= 0) & (blk < nb)
            bc = tl.where(valid, blk, 0)
            tl.atomic_or(
                bm_base + (bc >> 2),
                tl.where(valid, bit << ((bc & 3) * 8), 0),
                mask=valid,
            )


@triton.jit
def _qsa_union_compact_kernel(
    bitmap_ptr,
    group_req_ptr,
    group_nb_ptr,
    block_table_ptr,
    union_phys_ptr,
    union_blks_ptr,
    union_masks_ptr,
    union_len_ptr,
    stride_table_req,
    nb_words,
    max_u,
    num_cache_blocks,
    CR: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    BC: tl.constexpr,
) -> None:
    """Compact non-zero bitmap entries per group into sorted (phys_tok0, logical_blk, u8_mask)."""
    g = tl.program_id(0)
    nb = tl.load(group_nb_ptr + g)
    req = tl.load(group_req_ptr + g)
    bt_base = block_table_ptr + req.to(tl.int64) * stride_table_req
    bm_base = bitmap_ptr + g.to(tl.int64) * nb_words
    up_base = union_phys_ptr + g.to(tl.int64) * max_u
    ub_base = union_blks_ptr + g.to(tl.int64) * max_u
    um_base = union_masks_ptr + g.to(tl.int64) * max_u
    out_pos = 0
    ob = tl.arange(0, BC)
    for b0 in range(0, nb, BC):
        blk = b0 + ob
        in_rng = blk < nb
        w = tl.load(bm_base + (blk >> 2), mask=in_rng, other=0)
        m = ((w >> ((blk & 3) * 8)) & 0xFF).to(tl.uint8)
        nz = in_rng & (m != 0)
        cnt = tl.sum(nz.to(tl.int32), axis=0)
        if cnt > 0:
            tok0 = blk * CR
            logical_page = tok0 // PAGE_SIZE
            page_ok = nz & (logical_page < PAGE_TABLE_WIDTH)
            phys_page = tl.load(
                bt_base + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
                mask=page_ok,
                other=-1,
            )
            valid = page_ok & (phys_page >= 0) & (phys_page < num_cache_blocks)
            vcnt = tl.sum(valid.to(tl.int32), axis=0)
            if vcnt > 0:
                dst = out_pos + tl.cumsum(valid.to(tl.int32), axis=0) - 1
                store_ok = valid & (dst < max_u)
                ptok0 = phys_page * PAGE_SIZE + (tok0 % PAGE_SIZE)
                tl.store(up_base + dst, ptok0, mask=store_ok)
                tl.store(ub_base + dst, blk, mask=store_ok)
                tl.store(um_base + dst, m, mask=store_ok)
                out_pos += vcnt
    tl.store(union_len_ptr + g, tl.minimum(out_pos, max_u))


@triton.jit
def _qsa_union_attn_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    k_scale_ptr,
    v_scale_ptr,
    group_row0_ptr,
    group_nrows_ptr,
    group_req_ptr,
    seq_lens_ptr,
    positions_ptr,
    union_phys_ptr,
    union_blks_ptr,
    union_masks_ptr,
    union_len_ptr,
    output_ptr,
    gate_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_k_scale,
    stride_v_scale,
    stride_output_row,
    stride_output_head,
    stride_gate_row,
    stride_gate_head,
    num_cache_blocks,
    max_u,
    PAGE_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    H_BLOCKS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    CR: tl.constexpr,
    G: tl.constexpr,
    BM: tl.constexpr,
    BLOCK_BLKS: tl.constexpr,
    KV_FMT: tl.constexpr,
    SPLIT_D: tl.constexpr,
    HAS_GATE: tl.constexpr = False,
) -> None:
    """Attend G consecutive queries over their sorted block union with exact per-query masking."""
    pid0 = tl.program_id(0)
    kv_head = pid0 // H_BLOCKS
    h_blk = pid0 % H_BLOCKS
    g = tl.program_id(1)

    BLOCK_N: tl.constexpr = BLOCK_BLKS * CR
    HD2: tl.constexpr = HEAD_DIM // 2
    TAIL_GUARD: tl.constexpr = (G + CR - 1) // CR + 1
    softmax_scale_log2: tl.constexpr = (HEAD_DIM**-0.5) * 1.4426950408889634

    row0 = tl.load(group_row0_ptr + g)
    nrows = tl.load(group_nrows_ptr + g)
    req = tl.load(group_req_ptr + g)
    req_seq_len = tl.load(seq_lens_ptr + req)

    om = tl.arange(0, BM)
    q_local = om // HEAD_TILE
    h_local = h_blk * HEAD_TILE + (om - q_local * HEAD_TILE)
    q_row = (row0 + q_local).to(tl.int64)
    valid_m = (q_local < nrows) & (h_local < GROUP_SIZE)
    q_head = kv_head * GROUP_SIZE + h_local
    q_bit = (1 << tl.minimum(q_local, 7)).to(tl.uint8)
    q_pos = tl.load(positions_ptr + q_row, mask=valid_m, other=-1)

    U = tl.load(union_len_ptr + g)
    o_base = (
        output_ptr
        + q_row[:, None] * stride_output_row
        + q_head[:, None] * stride_output_head
    )
    if U <= 0:
        if SPLIT_D:
            od0 = tl.arange(0, HD2)
            od1 = HD2 + od0
            z = tl.zeros((BM, HD2), dtype=tl.float32).to(output_ptr.dtype.element_ty)
            tl.store(o_base + od0[None, :], z, mask=valid_m[:, None])
            tl.store(o_base + od1[None, :], z, mask=valid_m[:, None])
        else:
            offs_d = tl.arange(0, HEAD_DIM)
            z = tl.zeros((BM, HEAD_DIM), dtype=tl.float32).to(
                output_ptr.dtype.element_ty
            )
            tl.store(o_base + offs_d[None, :], z, mask=valid_m[:, None])
        return

    q_base = q_ptr + q_row[:, None] * stride_q_row + q_head[:, None] * stride_q_head
    if SPLIT_D:
        od0 = tl.arange(0, HD2)
        od1 = HD2 + od0
        q0 = tl.load(q_base + od0[None, :], mask=valid_m[:, None], other=0.0)
        q1 = tl.load(q_base + od1[None, :], mask=valid_m[:, None], other=0.0)
        acc0 = tl.zeros((BM, HD2), dtype=tl.float32)
        acc1 = tl.zeros((BM, HD2), dtype=tl.float32)
    else:
        offs_d = tl.arange(0, HEAD_DIM)
        q_tile = tl.load(q_base + offs_d[None, :], mask=valid_m[:, None], other=0.0)
        acc = tl.zeros((BM, HEAD_DIM), dtype=tl.float32)

    up_base = union_phys_ptr + g.to(tl.int64) * max_u
    ub_base = union_blks_ptr + g.to(tl.int64) * max_u
    um_base = union_masks_ptr + g.to(tl.int64) * max_u

    max_value = tl.full((BM,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BM,), dtype=tl.float32)
    on = tl.arange(0, BLOCK_N)
    ob_idx = on // CR
    or_idx = on - ob_idx * CR

    for u0 in range(0, U, BLOCK_BLKS):
        u_off = u0 + ob_idx
        u_valid = u_off < U
        ptok0 = tl.load(up_base + u_off, mask=u_valid, other=0)
        ptok = ptok0 + or_idx
        phys_page = (ptok // PAGE_SIZE).to(tl.int64)
        page_off = ptok % PAGE_SIZE
        kv_valid = u_valid & (phys_page >= 0) & (phys_page < num_cache_blocks)
        safe_page = tl.maximum(phys_page, 0)
        bmask = tl.load(um_base + u_off, mask=u_valid, other=0)

        scale_rows = safe_page * PAGE_SIZE + page_off
        k_row_base = (
            safe_page * stride_k_block
            + page_off * stride_k_token
            + kv_head * stride_k_head
        )
        v_row_base = (
            safe_page * stride_v_block
            + page_off * stride_v_token
            + kv_head * stride_v_head
        )
        key_scales = kv_row_scale(
            k_scale_ptr + scale_rows * stride_k_scale + kv_head, kv_valid, KV_FMT
        )
        value_scales = kv_row_scale(
            v_scale_ptr + scale_rows * stride_v_scale + kv_head, kv_valid, KV_FMT
        )

        if SPLIT_D:
            if KV_FMT == "none":
                k0 = tl.trans(
                    tl.load(
                        k_cache_ptr + k_row_base[:, None] + od0[None, :],
                        mask=kv_valid[:, None],
                        other=0.0,
                    )
                )
                scores = tl.dot(q0.to(k0.dtype), k0)
                k1 = tl.trans(
                    tl.load(
                        k_cache_ptr + k_row_base[:, None] + od1[None, :],
                        mask=kv_valid[:, None],
                        other=0.0,
                    )
                )
                scores = tl.dot(q1.to(k1.dtype), k1, acc=scores)
            else:
                k0 = tl.trans(
                    kv_tile(
                        k_cache_ptr + k_row_base[:, None] + od0[None, :],
                        kv_valid[:, None],
                        KV_FMT,
                    )
                )
                scores = tl.dot(q0.to(k0.dtype), k0)
                k1 = tl.trans(
                    kv_tile(
                        k_cache_ptr + k_row_base[:, None] + od1[None, :],
                        kv_valid[:, None],
                        KV_FMT,
                    )
                )
                scores = tl.dot(q1.to(k1.dtype), k1, acc=scores)
        else:
            if KV_FMT == "none":
                k_tile = tl.trans(
                    tl.load(
                        k_cache_ptr + k_row_base[:, None] + offs_d[None, :],
                        mask=kv_valid[:, None],
                        other=0.0,
                    )
                )
            elif KV_FMT == "nvfp4":
                slot_rows = scale_rows[:, None]
                k_tile = tl.trans(
                    kv_tile_fp4(
                        k_cache_ptr + k_row_base[:, None],
                        k_scale_ptr
                        + slot_rows * stride_k_scale
                        + kv_head * (HEAD_DIM // 16),
                        kv_valid,
                        HEAD_DIM,
                    )
                )
            else:
                k_tile = tl.trans(
                    kv_tile(
                        k_cache_ptr + k_row_base[:, None] + offs_d[None, :],
                        kv_valid[:, None],
                        KV_FMT,
                    )
                )
            scores = tl.dot(q_tile.to(k_tile.dtype), k_tile)

        scores *= softmax_scale_log2
        valid = (
            valid_m[:, None]
            & kv_valid[None, :]
            & ((bmask[None, :] & q_bit[:, None]) != 0)
        )
        if u0 + BLOCK_BLKS + TAIL_GUARD >= U:
            blk = tl.load(ub_base + u_off, mask=u_valid, other=0)
            tok_pos = blk * CR + or_idx
            valid = (
                valid
                & (tok_pos[None, :] <= q_pos[:, None])
                & (tok_pos[None, :] < req_seq_len)
            )
        scores = tl.where(valid, scores * key_scales[None, :], -1.0e20)

        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(valid, tl.math.exp2(scores - next_max[:, None]), 0.0)
        p_scaled = probabilities * value_scales[None, :]

        if SPLIT_D:
            if KV_FMT == "none":
                v0 = tl.load(
                    v_cache_ptr + v_row_base[:, None] + od0[None, :],
                    mask=kv_valid[:, None],
                    other=0.0,
                )
                acc0 = tl.dot(p_scaled.to(v0.dtype), v0, acc=acc0 * alpha[:, None])
                v1 = tl.load(
                    v_cache_ptr + v_row_base[:, None] + od1[None, :],
                    mask=kv_valid[:, None],
                    other=0.0,
                )
                acc1 = tl.dot(p_scaled.to(v1.dtype), v1, acc=acc1 * alpha[:, None])
            else:
                v0 = kv_tile(
                    v_cache_ptr + v_row_base[:, None] + od0[None, :],
                    kv_valid[:, None],
                    KV_FMT,
                )
                acc0 = tl.dot(p_scaled.to(v0.dtype), v0, acc=acc0 * alpha[:, None])
                v1 = kv_tile(
                    v_cache_ptr + v_row_base[:, None] + od1[None, :],
                    kv_valid[:, None],
                    KV_FMT,
                )
                acc1 = tl.dot(p_scaled.to(v1.dtype), v1, acc=acc1 * alpha[:, None])
        else:
            if KV_FMT == "none":
                v_tile = tl.load(
                    v_cache_ptr + v_row_base[:, None] + offs_d[None, :],
                    mask=kv_valid[:, None],
                    other=0.0,
                )
            elif KV_FMT == "nvfp4":
                slot_rows = scale_rows[:, None]
                v_tile = kv_tile_fp4(
                    v_cache_ptr + v_row_base[:, None],
                    v_scale_ptr
                    + slot_rows * stride_v_scale
                    + kv_head * (HEAD_DIM // 16),
                    kv_valid,
                    HEAD_DIM,
                )
            else:
                v_tile = kv_tile(
                    v_cache_ptr + v_row_base[:, None] + offs_d[None, :],
                    kv_valid[:, None],
                    KV_FMT,
                )
            acc = tl.dot(p_scaled.to(v_tile.dtype), v_tile, acc=acc * alpha[:, None])

        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    inv_norm = tl.where(has_values, 1.0 / tl.maximum(normalizer, 1.0e-20), 0.0)
    if SPLIT_D:
        out0 = (acc0 * inv_norm[:, None]).to(output_ptr.dtype.element_ty)
        out1 = (acc1 * inv_norm[:, None]).to(output_ptr.dtype.element_ty)
        if HAS_GATE:
            g_base = (
                gate_ptr
                + q_row[:, None] * stride_gate_row
                + q_head[:, None] * stride_gate_head
            )
            g0 = tl.load(g_base + od0[None, :], mask=valid_m[:, None], other=0.0).to(
                tl.float32
            )
            g1 = tl.load(g_base + od1[None, :], mask=valid_m[:, None], other=0.0).to(
                tl.float32
            )
            out0 = (out0.to(tl.float32) * tl.sigmoid(g0)).to(
                output_ptr.dtype.element_ty
            )
            out1 = (out1.to(tl.float32) * tl.sigmoid(g1)).to(
                output_ptr.dtype.element_ty
            )
        tl.store(o_base + od0[None, :], out0, mask=valid_m[:, None])
        tl.store(o_base + od1[None, :], out1, mask=valid_m[:, None])
    else:
        out_vals = (acc * inv_norm[:, None]).to(output_ptr.dtype.element_ty)
        if HAS_GATE:
            g_base = (
                gate_ptr
                + q_row[:, None] * stride_gate_row
                + q_head[:, None] * stride_gate_head
            )
            gv = tl.load(g_base + offs_d[None, :], mask=valid_m[:, None], other=0.0).to(
                tl.float32
            )
            out_vals = (out_vals.to(tl.float32) * tl.sigmoid(gv)).to(
                output_ptr.dtype.element_ty
            )
        tl.store(o_base + offs_d[None, :], out_vals, mask=valid_m[:, None])


def qsa_union_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    positions: torch.Tensor,
    group_map: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int],
    compress_ratio: int,
    block_topk: int,
    out: torch.Tensor | None = None,
    kv_format: KVFormat = NONE,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    output_gate: torch.Tensor | None = None,
    strided_blocks: bool = True,
) -> torch.Tensor:
    """Exact union-grouped QSA sparse prefill attention over paged K/V caches (KL=0.0)."""
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("QSA union attention received invalid Q/K/V shapes")
    if logical_indices.ndim != 2 or logical_indices.shape[0] != q.shape[0]:
        raise ValueError("QSA union indices must have one row per query")
    if (
        positions.dtype != torch.int32
        or positions.shape != (q.shape[0],)
        or positions.stride(0) != 1
    ):
        raise ValueError("QSA union positions must be contiguous int32 [T]")
    head_dim = q.shape[2]
    num_q_heads = q.shape[1]
    num_kv_heads = k_cache.shape[2]
    page_size = k_cache.shape[1]
    assert head_dim >= 16 and (head_dim & (head_dim - 1)) == 0
    assert num_q_heads % num_kv_heads == 0
    assert page_size % compress_ratio == 0
    if not kv_format.quantized:
        assert q.dtype == k_cache.dtype == v_cache.dtype
    k_scale_arg, v_scale_arg, stride_k_scale, stride_v_scale = kv_scale_args(
        kv_format,
        k_cache,
        v_cache,
        k_scale,
        v_scale,
        q,
        shape=(k_cache.shape[0] * k_cache.shape[1], num_kv_heads),
    )
    if out is None:
        out = torch.empty_like(q)
    assert out.shape == q.shape and out.dtype == q.dtype and out.stride(2) == 1
    has_gate = output_gate is not None
    if has_gate:
        assert (
            output_gate.shape == q.shape
            and output_gate.dtype == q.dtype
            and output_gate.stride(2) == 1
        )
        gate_arg = output_gate
        stride_gate_row, stride_gate_head = output_gate.stride(0), output_gate.stride(1)
    else:
        gate_arg = out
        stride_gate_row, stride_gate_head = 0, 0

    group_row0, group_nrows, group_req, group_nb, max_nb = group_map
    n_groups = int(group_row0.numel())
    if not q.shape[0] or not n_groups:
        return out
    if max_nb <= 0:
        out.zero_()
        return out

    dev = q.device
    group_size = num_q_heads // num_kv_heads
    g_rows, head_tile, h_blocks, bm = union_group_shape(group_size)
    nb_words = max(1, triton.cdiv(max_nb, 4))
    max_u = max(1, min(max_nb, g_rows * (block_topk + 1)))
    select_width = logical_indices.shape[1]
    block_slots = min(block_topk + 1, triton.cdiv(select_width, compress_ratio))
    bk_sc = min(
        256,
        triton.next_power_of_2(
            max(block_slots if strided_blocks else select_width, 32)
        ),
    )

    # Tile shapes verified safe for sm_89 99 KiB opt-in SMEM and 255 regs/thread.
    split_d = (head_dim >= 256) and (kv_format.name != "nvfp4")
    if kv_format.name == "nvfp4":
        block_blks = max(1, 16 // compress_ratio)
        num_warps = 8 if bm >= 64 else 4
    elif split_d:
        block_blks = max(1, 32 // compress_ratio)
        num_warps = 8 if bm >= 64 else 4
    else:
        block_blks = max(1, 32 // compress_ratio)
        num_warps = 4

    groups_per_chunk = max(1, min(n_groups, _QSA_UNION_MAX_BM_BYTES // (nb_words * 4)))
    for g0 in range(0, n_groups, groups_per_chunk):
        g1 = min(g0 + groups_per_chunk, n_groups)
        ng = g1 - g0
        gr0 = group_row0[g0:g1]
        grn = group_nrows[g0:g1]
        grq = group_req[g0:g1]
        gnb = group_nb[g0:g1]

        bitmap = torch.zeros((ng, nb_words), dtype=torch.int32, device=dev)
        union_phys = torch.empty((ng, max_u), dtype=torch.int32, device=dev)
        union_blks = torch.empty((ng, max_u), dtype=torch.int32, device=dev)
        union_masks = torch.empty((ng, max_u), dtype=torch.uint8, device=dev)
        union_len = torch.empty((ng,), dtype=torch.int32, device=dev)

        _qsa_union_scatter_kernel[(ng, g_rows)](
            logical_indices,
            gr0,
            grn,
            gnb,
            bitmap,
            logical_indices.stride(0),
            nb_words,
            SELECT_WIDTH=select_width,
            BLOCK_SLOTS=block_slots,
            CR=compress_ratio,
            BK=bk_sc,
            STRIDED_BLOCKS=strided_blocks,
            num_warps=4,
        )
        _qsa_union_compact_kernel[(ng,)](
            bitmap,
            grq,
            gnb,
            block_table,
            union_phys,
            union_blks,
            union_masks,
            union_len,
            block_table.stride(0),
            nb_words,
            max_u,
            k_cache.shape[0],
            CR=compress_ratio,
            PAGE_SIZE=page_size,
            PAGE_TABLE_WIDTH=block_table.shape[1],
            BC=256,
            num_warps=4,
        )
        _qsa_union_attn_kernel[(num_kv_heads * h_blocks, ng)](
            q,
            k_cache,
            v_cache,
            k_scale_arg,
            v_scale_arg,
            gr0,
            grn,
            grq,
            seq_lens,
            positions,
            union_phys,
            union_blks,
            union_masks,
            union_len,
            out,
            gate_arg,
            q.stride(0),
            q.stride(1),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            stride_k_scale,
            stride_v_scale,
            out.stride(0),
            out.stride(1),
            stride_gate_row,
            stride_gate_head,
            k_cache.shape[0],
            max_u,
            PAGE_SIZE=page_size,
            GROUP_SIZE=group_size,
            HEAD_TILE=head_tile,
            H_BLOCKS=h_blocks,
            HEAD_DIM=head_dim,
            CR=compress_ratio,
            G=g_rows,
            BM=bm,
            BLOCK_BLKS=block_blks,
            KV_FMT=kv_format.name,
            SPLIT_D=split_d,
            HAS_GATE=has_gate,
            num_warps=num_warps,
            num_stages=1,
        )
    return out


__all__ = [
    "QSA_UNION_MIN_ROWS",
    "qsa_union_eligible",
    "qsa_union_group_map",
    "qsa_union_paged_attention",
    "union_group_shape",
]
