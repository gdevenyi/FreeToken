# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM (vllm/models/qwen4_exp/nvidia/ops/qsa.py)
"""QSA block scoring over the paged compressed-key slab."""

from __future__ import annotations

import functools
import math

import torch
import triton
import triton.language as tl
from freetoken.kernel.triton.bf16_linear import pdl_enabled
from freetoken.kernel.triton.e4m3_compat import e4m3_native_cx, e4m3_u8_to_f32
from triton.language import target_info
from triton.runtime.jit import constexpr_function

# The column axis is sized for the longest context, so most programs of a short context exit at once.
# Decode and spec verify rows: few programs, each pipelining its strided tiles. Prefill rows: more programs to balance rows of different lengths, 8 consecutive tiles each.
DECODE_MAX_ROWS = 64
DECODE_PROGRAMS_PER_SM = 2
PREFILL_PROGRAMS_PER_SM = 64
_PROGRAMS_PER_SM = PREFILL_PROGRAMS_PER_SM
# A program scores up to this many rows of one request (spec verify) against each key tile it loads.
MAX_ROWS_PER_REQUEST = 16
# Minimum shared physical prefix pages across concurrent decode/verify requests to amortize index loads.
SHARED_PREFIX_MIN_PAGES = 128
# Query rows per shared-prefix scoring program (matches _qsa_mqa_paged_rows_kernel exact 4-head tile).
SHARED_PREFIX_GROUP_ROWS = 16


@functools.cache
def sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@constexpr_function
def _e4m3_exact_fp8_dot_cx():
    """Blackwell (sm_100+) e4m3 MMA accumulates in exact fp32; Ada (sm_89) e4m3 MMA uses a
    low-precision internal accumulator (~14-bit mantissa, max_err ~2e-3) that flips top-k
    block selection, while Hopper (sm_90) converts e4m3 to f16 under num_warps=2 anyway."""
    return e4m3_native_cx() and target_info.cuda_capability_geq(10, 0)


@triton.jit
def _e4m3_operand(codes):
    """e4m3 codes as an exact dot operand: fp8 on sm_100+, single-instruction e4m3->f16 on
    sm_89/sm_90 (exact fp32 f16 MMA), decoded to bf16 below sm_89."""
    if _e4m3_exact_fp8_dot_cx():
        return codes.to(tl.float8e4nv, bitcast=True)
    elif e4m3_native_cx():
        return codes.to(tl.float8e4nv, bitcast=True).to(tl.float16)
    else:
        return e4m3_u8_to_f32(codes).to(tl.bfloat16)


@triton.jit
def _qsa_mqa_paged_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    token_to_req_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    visible_blocks_ptr,
    logits_ptr,
    start_col_ptr,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_cache_block,
    stride_cache_token,
    stride_cache_dim,
    stride_table_req,
    stride_table_page,
    stride_logits_row,
    num_rows,
    num_columns,
    num_pages,
    num_requests,
    score_divisor,
    min_scored,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    TILES_PER_PROG: tl.constexpr,
    STAGES: tl.constexpr,
    ROWS: tl.constexpr,
    ROW_SLOTS: tl.constexpr,
    HEADS_P: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    FP8: tl.constexpr,
    USE_PDL: tl.constexpr,
    HAS_START_COL: tl.constexpr = False,
) -> None:
    # One program scores ROWS consecutive rows of one request, so each key tile is loaded once for all of them.
    row0 = tl.program_id(0) * ROWS
    slots = tl.arange(0, ROW_SLOTS)
    slot_valid = slots < ROWS
    rows = row0 + slots
    dims = tl.arange(0, BLOCK_D)
    request = tl.load(token_to_req_ptr + row0)
    req_ok = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_positions = tl.load(query_positions_ptr + rows, mask=slot_valid, other=0)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request,
        mask=req_ok,
        other=0,
    )
    visible = tl.minimum(
        (query_positions + 1) // COMPRESS_RATIO,
        sequence_length // COMPRESS_RATIO,
    )
    visible = tl.where(slot_valid, visible, 0)
    max_visible = tl.max(visible, axis=0)
    # Top-k is bounded by visible_blocks, so columns beyond it need no value; rows of at most min_scored blocks keep them all unscored.
    num_tiles = tl.minimum(tl.cdiv(max_visible, BLOCK_N), tl.cdiv(num_columns, BLOCK_N))
    num_tiles = tl.where(max_visible <= min_scored, 0, num_tiles)
    if HAS_START_COL:
        start_col = tl.load(start_col_ptr + safe_request, mask=req_ok, other=0)
        start_tile = tl.minimum(tl.maximum(start_col, 0) // BLOCK_N, num_tiles)
    else:
        start_tile = 0
    rem_tiles = num_tiles - start_tile
    if tl.program_id(1) > 0 and tl.program_id(1) * TILES_PER_PROG >= rem_tiles:
        return
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    if tl.program_id(1) == 0:
        tl.store(visible_blocks_ptr + rows, visible, mask=slot_valid)
        if rem_tiles == 0:
            if USE_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            return

    # Rows x padded heads form the N dimension of the dot, at least 16 wide for the tensor cores.
    n = tl.arange(0, ROW_SLOTS * HEADS_P)
    n_slot = n // HEADS_P
    n_head = n % HEADS_P
    n_valid = (n_slot < ROWS) & (n_head < NUM_HEADS)
    query = tl.load(
        q_ptr
        + (row0 + n_slot)[None, :] * stride_q_row
        + n_head[None, :] * stride_q_head
        + dims[:, None] * stride_q_dim,
        mask=n_valid[None, :] & (dims[:, None] < HEAD_DIM),
        other=0,
    )
    if FP8:
        query = _e4m3_operand(query)
    column_offsets = tl.arange(0, BLOCK_N)
    # Chunks of TILES_PER_PROG tiles go round-robin over the programs; one flat loop pipelines across them.
    chunks = tl.cdiv(rem_tiles, TILES_PER_PROG)
    my_tiles = tl.cdiv(chunks - tl.program_id(1), tl.num_programs(1)) * TILES_PER_PROG
    if (chunks - 1 - tl.program_id(1)) % tl.num_programs(1) == 0:
        my_tiles -= chunks * TILES_PER_PROG - rem_tiles
    for step in tl.range(0, my_tiles, num_stages=STAGES):
        tile = (
            start_tile
            + (tl.program_id(1) + step // TILES_PER_PROG * tl.num_programs(1))
            * TILES_PER_PROG
            + step % TILES_PER_PROG
        )
        columns = tile * BLOCK_N + column_offsets
        live = columns < max_visible
        logical_page = tl.minimum(columns // PAGE_SIZE, PAGE_TABLE_WIDTH - 1)
        page_offset = columns % PAGE_SIZE
        physical_page = tl.load(
            page_table_ptr
            + safe_request * stride_table_req
            + logical_page * stride_table_page,
            mask=live,
            other=-1,
        )
        page_valid = live & (physical_page >= 0) & (physical_page < num_pages)
        # physical_page * block stride can overflow int32 for large caches.
        safe_physical_page = tl.maximum(physical_page, 0).to(tl.int64)
        keys = tl.load(
            k_cache_ptr
            + safe_physical_page[:, None] * stride_cache_block
            + page_offset[:, None] * stride_cache_token
            + dims[None, :] * stride_cache_dim,
            mask=page_valid[:, None] & (dims[None, :] < HEAD_DIM),
            other=0,
            eviction_policy="evict_first",
        )
        if FP8:
            keys = _e4m3_operand(keys)
        scores = tl.dot(keys, query, out_dtype=tl.float32)
        scores = tl.where(n_valid[None, :], tl.maximum(scores, 0.0), 0.0)
        score = (
            tl.sum(tl.reshape(scores, (BLOCK_N, ROW_SLOTS, HEADS_P)), axis=2)
            / score_divisor
        )
        tl.store(
            logits_ptr + rows[None, :] * stride_logits_row + columns[:, None],
            tl.where(page_valid[:, None], score, -float("inf")),
            mask=slot_valid[None, :]
            & (columns[:, None] < visible[None, :])
            & (columns[:, None] < num_columns),
        )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _qsa_mqa_paged_rows_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    tile_map_ptr,
    token_to_req_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_cache_block,
    stride_cache_token,
    stride_cache_dim,
    stride_table_req,
    stride_table_page,
    stride_tile_map,
    stride_logits_row,
    num_tiles,
    num_columns,
    num_pages,
    num_requests,
    score_divisor,
    min_scored,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROWS: tl.constexpr,
    TILES_PER_PROG: tl.constexpr,
    STAGES: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    FP8: tl.constexpr,
) -> None:
    """Prefill scoring, ROWS query rows x 4 heads per program.

    The rows of a tile all belong to one request (``tile_map`` holds each tile's first row
    and row count, cut at request boundaries), so one key tile serves every row. Each head
    is its own ``[BLOCK_N, ROWS]`` dot and the head sum keeps the one-row kernel's order
    ``(h0 + h1) + (h2 + h3)``: every score is bitwise the one-row kernel's.
    """
    tile = tl.program_id(0)
    row0 = tl.load(tile_map_ptr + tile)
    nrows = tl.load(tile_map_ptr + stride_tile_map + tile)
    dims = tl.arange(0, BLOCK_D)
    lanes = tl.arange(0, ROWS)
    row_live = lanes < nrows
    rows = row0 + lanes
    request = tl.load(token_to_req_ptr + row0)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_position = tl.load(query_positions_ptr + rows, mask=row_live, other=0)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request,
        mask=(request >= 0) & (request < num_requests),
        other=0,
    )
    visible = tl.minimum(
        (query_position + 1) // COMPRESS_RATIO,
        sequence_length // COMPRESS_RATIO,
    )
    visible = tl.where(row_live, visible, 0)
    if tl.program_id(1) == 0:
        tl.store(visible_blocks_ptr + rows, visible, mask=row_live)
    visible_max = tl.max(visible, axis=0)
    # Top-k is bounded by visible_blocks, so columns beyond it need no value; rows of at most min_scored blocks keep them all unscored.
    num_col_tiles = tl.minimum(
        tl.cdiv(visible_max, BLOCK_N), tl.cdiv(num_columns, BLOCK_N)
    )
    num_col_tiles = tl.where(visible_max <= min_scored, 0, num_col_tiles)
    if tl.program_id(1) * TILES_PER_PROG >= num_col_tiles:
        return

    q_rows = (
        q_ptr + rows[None, :].to(tl.int64) * stride_q_row + dims[:, None] * stride_q_dim
    )
    q_mask = row_live[None, :] & (dims[:, None] < HEAD_DIM)
    query0 = tl.load(q_rows + 0 * stride_q_head, mask=q_mask, other=0)
    query1 = tl.load(q_rows + 1 * stride_q_head, mask=q_mask, other=0)
    query2 = tl.load(q_rows + 2 * stride_q_head, mask=q_mask, other=0)
    query3 = tl.load(q_rows + 3 * stride_q_head, mask=q_mask, other=0)
    if FP8:
        query0 = _e4m3_operand(query0)
        query1 = _e4m3_operand(query1)
        query2 = _e4m3_operand(query2)
        query3 = _e4m3_operand(query3)
    column_offsets = tl.arange(0, BLOCK_N)
    out_rows = logits_ptr + rows[None, :].to(tl.int64) * stride_logits_row
    for chunk in range(
        tl.program_id(1), tl.cdiv(num_col_tiles, TILES_PER_PROG), tl.num_programs(1)
    ):
        tile_start = chunk * TILES_PER_PROG
        tile_end = tl.minimum(tile_start + TILES_PER_PROG, num_col_tiles)
        for col_tile in tl.range(tile_start, tile_end, num_stages=STAGES):
            columns = col_tile * BLOCK_N + column_offsets
            live = columns < visible_max
            logical_page = tl.minimum(columns // PAGE_SIZE, PAGE_TABLE_WIDTH - 1)
            page_offset = columns % PAGE_SIZE
            physical_page = tl.load(
                page_table_ptr
                + safe_request * stride_table_req
                + logical_page * stride_table_page,
                mask=live,
                other=-1,
            )
            page_valid = live & (physical_page >= 0) & (physical_page < num_pages)
            # physical_page * block stride can overflow int32 for large caches.
            safe_physical_page = tl.maximum(physical_page, 0).to(tl.int64)
            keys = tl.load(
                k_cache_ptr
                + safe_physical_page[:, None] * stride_cache_block
                + page_offset[:, None] * stride_cache_token
                + dims[None, :] * stride_cache_dim,
                mask=page_valid[:, None] & (dims[None, :] < HEAD_DIM),
                other=0,
                eviction_policy="evict_first",
            )
            if FP8:
                keys = _e4m3_operand(keys)
            s0 = tl.maximum(tl.dot(keys, query0, out_dtype=tl.float32), 0.0)
            s1 = tl.maximum(tl.dot(keys, query1, out_dtype=tl.float32), 0.0)
            s2 = tl.maximum(tl.dot(keys, query2, out_dtype=tl.float32), 0.0)
            s3 = tl.maximum(tl.dot(keys, query3, out_dtype=tl.float32), 0.0)
            score = ((s0 + s1) + (s2 + s3)) / score_divisor
            tl.store(
                out_rows + columns[:, None],
                tl.where(page_valid[:, None], score, -float("inf")),
                mask=(columns[:, None] < visible[None, :])
                & (columns[:, None] < num_columns),
            )


def qsa_score_tile_map(
    qo_indptr: torch.Tensor,
    start: int,
    end: int,
    rows_per_tile: int,
    device: torch.device,
) -> torch.Tensor:
    """``[2, tiles]`` int32 (first row, row count) of rows ``[start, end)``, relative to
    ``start``, in tiles of at most ``rows_per_tile`` rows that never cross a request boundary
    of the host-side ``qo_indptr`` (cu_seqlens)."""

    bounds = [int(x) for x in qo_indptr.tolist()]
    firsts: list[int] = []
    counts: list[int] = []
    for lo, hi in zip(bounds, bounds[1:]):
        lo, hi = max(lo, start), min(hi, end)
        for row in range(lo, hi, rows_per_tile):
            firsts.append(row - start)
            counts.append(min(rows_per_tile, hi - row))
    host = torch.tensor([firsts, counts], dtype=torch.int32)
    if device.type == "cuda":
        host = host.pin_memory()
    return host.to(device, non_blocking=True)


SCORE_ROWS = 16


def qsa_mqa_paged_rows(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    tile_map: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    logits: torch.Tensor,
    visible_blocks: torch.Tensor,
    score_scale: float | None = None,
    rows_per_tile: int = SCORE_ROWS,
    min_scored: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prefill form of :func:`qsa_mqa_paged`: the same scores bit for bit, with
    ``rows_per_tile`` query rows of one request per program instead of one row padded to 16
    heads. ``tile_map`` comes from :func:`qsa_score_tile_map` over the same rows and must use
    the same ``rows_per_tile``. Needs exactly 4 index heads."""

    if q.ndim != 3 or q.shape[1] != 4 or q.shape[2] <= 0:
        raise ValueError("QSA row-tiled scoring needs a [rows, 4, head_dim] query")
    if k_cache.ndim != 4 or k_cache.shape[2] != 1 or k_cache.shape[3] != q.shape[2]:
        raise ValueError(
            "QSA cache must be [pages, page_size, 1, head_dim] matching the query"
        )
    if token_to_req.shape != (q.shape[0],) or query_positions.shape != (q.shape[0],):
        raise ValueError("QSA request mapping and positions must match query rows")
    if sequence_lengths.shape != (page_table.shape[0],):
        raise ValueError("QSA sequence lengths must match page-table requests")
    if (
        q.dtype not in (torch.bfloat16, torch.float16, torch.uint8)
        or k_cache.dtype != q.dtype
    ):
        raise ValueError(
            f"QSA scoring supports bf16, fp16, or packed fp8 (uint8), got query={q.dtype} keys={k_cache.dtype}"
        )
    if (
        tile_map.ndim != 2
        or tile_map.shape[0] != 2
        or tile_map.dtype != torch.int32
        or tile_map.stride(1) != 1
    ):
        raise ValueError(
            "QSA tile map must be [2, tiles] int32 with unit column stride"
        )
    if rows_per_tile < 16 or rows_per_tile & (rows_per_tile - 1):
        raise ValueError("rows_per_tile must be a power of two >= 16 (the dot's N)")
    score_divisor = math.sqrt(q.shape[2]) if score_scale is None else score_scale
    columns = logits.shape[1]
    tiles = tile_map.shape[1]
    if not q.shape[0] or not columns or not tiles:
        return logits, visible_blocks
    BLOCK_N = 64
    fp8 = k_cache.dtype == torch.uint8
    BLOCK_D = max(32 if fp8 else 16, triton.next_power_of_2(q.shape[2]))
    # Small tile counts (verify batches bs=1..8 or short prefills) need finer column
    # parallelism to saturate all SMs, matching qsa_mqa_paged's rows<=32 heuristic.
    tiles_per_program = 1 if tiles <= 16 else 8
    # Cap column-axis programs at _PROGRAMS_PER_SM per SM in total (same cap as qsa_mqa_paged)
    # so 1M YaRN page tables do not launch tens of thousands of immediately-exiting CTAs.
    chunks = triton.cdiv(columns, BLOCK_N * tiles_per_program)
    programs = min(
        chunks, triton.cdiv(_PROGRAMS_PER_SM * sm_count(q.device.index), tiles)
    )
    _qsa_mqa_paged_rows_kernel[(tiles, programs)](
        q,
        k_cache,
        page_table,
        tile_map,
        token_to_req,
        query_positions,
        sequence_lengths,
        visible_blocks,
        logits,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(3),
        page_table.stride(0),
        page_table.stride(1),
        tile_map.stride(0),
        logits.stride(0),
        tiles,
        columns,
        k_cache.shape[0],
        page_table.shape[0],
        float(score_divisor),
        min_scored,
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=page_table.shape[1],
        HEAD_DIM=q.shape[2],
        BLOCK_N=BLOCK_N,
        BLOCK_D=BLOCK_D,
        ROWS=rows_per_tile,
        TILES_PER_PROG=tiles_per_program,
        STAGES=2,
        COMPRESS_RATIO=compress_ratio,
        FP8=fp8,
        num_warps=2 if fp8 else 4,
    )
    return logits, visible_blocks


def qsa_mqa_paged(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    logits: torch.Tensor,
    visible_blocks: torch.Tensor,
    score_scale: float | None = None,
    rows_per_request: int = 1,
    min_scored: int = 0,
    start_col: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute QSA scores directly from a paged compressed-key cache.

    With ``rows_per_request`` > 1 the rows come in groups of that many consecutive rows of one request, and each group shares its key loads.
    A group whose rows all see at most ``min_scored`` blocks is not scored; ``visible_blocks`` is written for every row.
    """

    if q.ndim != 3 or q.shape[1] <= 0 or q.shape[2] <= 0:
        raise ValueError("QSA query must be [rows, heads, head_dim]")
    if k_cache.ndim != 4 or k_cache.shape[2] != 1:
        raise ValueError("QSA cache must be [pages, page_size, 1, head_dim]")
    if k_cache.shape[3] != q.shape[2] or k_cache.dtype != q.dtype:
        raise ValueError("QSA query and cache dimensions must match")
    if token_to_req.shape != (q.shape[0],) or query_positions.shape != (q.shape[0],):
        raise ValueError("QSA request mapping and positions must match query rows")
    if sequence_lengths.shape != (page_table.shape[0],):
        raise ValueError("QSA sequence lengths must match page-table requests")
    if (
        not 1 <= rows_per_request <= MAX_ROWS_PER_REQUEST
        or q.shape[0] % rows_per_request
    ):
        raise ValueError("QSA rows must split into groups of rows_per_request")
    score_divisor = math.sqrt(q.shape[2]) if score_scale is None else score_scale
    columns = logits.shape[1]
    if not q.shape[0] or not columns:
        return logits, visible_blocks
    BLOCK_N = 64
    fp8 = k_cache.dtype == torch.uint8
    # Triton's fp8 dot takes K >= 32, its bf16 dot K >= 16
    BLOCK_D = max(32 if fp8 else 16, triton.next_power_of_2(q.shape[2]))
    heads_p = triton.next_power_of_2(q.shape[1])
    row_slots = max(triton.next_power_of_2(rows_per_request), triton.cdiv(16, heads_p))
    groups = q.shape[0] // rows_per_request
    if q.shape[0] <= DECODE_MAX_ROWS:
        tiles_per_program, programs_per_sm = 1, DECODE_PROGRAMS_PER_SM
    else:
        tiles_per_program, programs_per_sm = 8, PREFILL_PROGRAMS_PER_SM
    chunks = triton.cdiv(columns, BLOCK_N * tiles_per_program)
    programs = min(
        chunks, triton.cdiv(programs_per_sm * sm_count(q.device.index), groups)
    )
    pdl = pdl_enabled()
    has_start_col = start_col is not None
    start_col_arg = start_col if has_start_col else sequence_lengths
    _qsa_mqa_paged_kernel[(groups, programs)](
        q,
        k_cache,
        page_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        visible_blocks,
        logits,
        start_col_arg,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(3),
        page_table.stride(0),
        page_table.stride(1),
        logits.stride(0),
        q.shape[0],
        columns,
        k_cache.shape[0],
        page_table.shape[0],
        float(score_divisor),
        min_scored,
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=page_table.shape[1],
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        BLOCK_N=BLOCK_N,
        BLOCK_D=BLOCK_D,
        TILES_PER_PROG=tiles_per_program,
        STAGES=2,
        ROWS=rows_per_request,
        ROW_SLOTS=row_slots,
        HEADS_P=heads_p,
        COMPRESS_RATIO=compress_ratio,
        FP8=fp8,
        USE_PDL=pdl,
        HAS_START_COL=has_start_col,
        # with more warps Hopper takes wgmma, whose fp8 accumulation is not exact
        num_warps=2,
        **({"launch_pdl": True} if pdl else {}),
    )
    return logits, visible_blocks


@triton.jit
def _qsa_plan_shared_prefix_kernel(
    block_table_ptr,
    seq_lens_ptr,
    positions_ptr,
    req_start_col_ptr,
    req_assigned_ptr,
    group_leader_ptr,
    group_cols_ptr,
    group_rows_ptr,
    group_nrows_ptr,
    stride_bt_req,
    stride_group_rows,
    num_requests,
    min_shared_pages,
    min_scored,
    PAGE_TABLE_WIDTH: tl.constexpr,
    CMP_PAGE_SIZE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROWS_PER_REQ: tl.constexpr,
    ROWS_PER_REQ_PAD: tl.constexpr,
    GROUP_ROWS: tl.constexpr,
    MAX_GROUPS: tl.constexpr,
    MAX_GROUPS_PAD: tl.constexpr,
    MAX_REQS_PAD: tl.constexpr,
    SCAN_PAGES: tl.constexpr,
) -> None:
    """Single-CTA CUDA-graph-safe shared-prefix planner over paged decode/verify batches.

    Groups requests sharing >= ``min_shared_pages`` identical physical pages at logical offset 0
    (each group holds 2..GROUP_ROWS//ROWS_PER_REQ requests so its compressed index keys are loaded
    once across the group). Zero CPU-GPU sync.
    """
    req_offs = tl.arange(0, MAX_REQS_PAD)
    req_mask = req_offs < num_requests
    req_zeros = tl.zeros((MAX_REQS_PAD,), dtype=tl.int32)
    tl.store(req_start_col_ptr + req_offs, req_zeros, mask=req_mask)
    tl.store(req_assigned_ptr + req_offs, req_zeros, mask=req_mask)
    grp_offs = tl.arange(0, MAX_GROUPS_PAD)
    grp_mask = grp_offs < MAX_GROUPS
    grp_zeros = tl.zeros((MAX_GROUPS_PAD,), dtype=tl.int32)
    tl.store(
        group_leader_ptr + grp_offs,
        tl.full((MAX_GROUPS_PAD,), -1, dtype=tl.int32),
        mask=grp_mask,
    )
    tl.store(group_cols_ptr + grp_offs, grp_zeros, mask=grp_mask)
    tl.store(group_nrows_ptr + grp_offs, grp_zeros, mask=grp_mask)

    if (min_shared_pages <= 0) | (min_shared_pages > PAGE_TABLE_WIDTH):
        return

    k_offs = tl.arange(0, ROWS_PER_REQ_PAD)
    k_valid = k_offs < ROWS_PER_REQ
    scan_offs = tl.arange(0, SCAN_PAGES)
    g_row_offs = tl.arange(0, GROUP_ROWS)
    MAX_REQS_PER_GROUP: tl.constexpr = GROUP_ROWS // ROWS_PER_REQ

    num_groups = 0
    for leader in range(0, num_requests):
        already = tl.load(req_assigned_ptr + leader)
        sl_l = tl.load(seq_lens_ptr + leader)
        pos_l = tl.load(
            positions_ptr + leader * ROWS_PER_REQ + k_offs, mask=k_valid, other=0
        )
        vis_l = tl.maximum(
            tl.minimum((pos_l + 1) // COMPRESS_RATIO, sl_l // COMPRESS_RATIO), 0
        )
        min_vis_l = tl.min(tl.where(k_valid, vis_l, 0x7FFFFFFF), axis=0)
        max_vis_l = tl.max(tl.where(k_valid, vis_l, 0), axis=0)
        cap_l = tl.minimum(min_vis_l // CMP_PAGE_SIZE, PAGE_TABLE_WIDTH)
        bt_l = block_table_ptr + leader.to(tl.int64) * stride_bt_req
        p0_l = tl.load(bt_l)
        pm_l = tl.load(bt_l + (min_shared_pages - 1))
        leader_ok = (
            (already == 0)
            & (num_groups < MAX_GROUPS)
            & (cap_l >= min_shared_pages)
            & (max_vis_l > min_scored)
            & (p0_l >= 0)
            & (pm_l >= 0)
        )
        if leader_ok:
            cur_lcp = cap_l
            members = 1
            gr_base = group_rows_ptr + num_groups.to(tl.int64) * stride_group_rows
            tl.store(gr_base + k_offs, leader * ROWS_PER_REQ + k_offs, mask=k_valid)
            tag = num_groups + 1
            for cand in range(leader + 1, num_requests):
                c_assigned = tl.load(req_assigned_ptr + cand)
                bt_c = block_table_ptr + cand.to(tl.int64) * stride_bt_req
                p0_c = tl.load(bt_c)
                pm_c = tl.load(bt_c + (min_shared_pages - 1))
                fast_ok = (
                    (c_assigned == 0)
                    & (members < MAX_REQS_PER_GROUP)
                    & (p0_c == p0_l)
                    & (pm_c == pm_l)
                )
                if fast_ok:
                    sl_c = tl.load(seq_lens_ptr + cand)
                    pos_c = tl.load(
                        positions_ptr + cand * ROWS_PER_REQ + k_offs,
                        mask=k_valid,
                        other=0,
                    )
                    vis_c = tl.maximum(
                        tl.minimum(
                            (pos_c + 1) // COMPRESS_RATIO, sl_c // COMPRESS_RATIO
                        ),
                        0,
                    )
                    min_vis_c = tl.min(tl.where(k_valid, vis_c, 0x7FFFFFFF), axis=0)
                    max_vis_c = tl.max(tl.where(k_valid, vis_c, 0), axis=0)
                    cap_c = tl.minimum(min_vis_c // CMP_PAGE_SIZE, PAGE_TABLE_WIDTH)
                    scan_lim = tl.minimum(cur_lcp, cap_c)
                    if (scan_lim >= min_shared_pages) & (max_vis_c > min_scored):
                        lcp = scan_lim
                        for p_base in range(0, scan_lim, SCAN_PAGES):
                            if lcp == scan_lim:
                                p_idx = p_base + scan_offs
                                m = p_idx < scan_lim
                                pl = tl.load(bt_l + p_idx, mask=m, other=-1)
                                pc = tl.load(bt_c + p_idx, mask=m, other=-2)
                                bad = m & ((pl != pc) | (pl < 0))
                                lcp = tl.min(tl.where(bad, p_idx, scan_lim), axis=0)
                        if lcp >= min_shared_pages:
                            cur_lcp = lcp
                            tl.store(
                                gr_base + members * ROWS_PER_REQ + k_offs,
                                cand * ROWS_PER_REQ + k_offs,
                                mask=k_valid,
                            )
                            tl.store(req_assigned_ptr + cand, tag)
                            members += 1
            if members >= 2:
                shared_cols = ((cur_lcp * CMP_PAGE_SIZE) // BLOCK_N) * BLOCK_N
                if shared_cols > 0:
                    tl.store(req_assigned_ptr + leader, tag)
                    used_rows = members * ROWS_PER_REQ
                    tl.store(
                        gr_base + g_row_offs,
                        tl.full((GROUP_ROWS,), -1, dtype=tl.int32),
                        mask=g_row_offs >= used_rows,
                    )
                    tl.store(group_leader_ptr + num_groups, leader)
                    tl.store(group_cols_ptr + num_groups, shared_cols)
                    tl.store(group_nrows_ptr + num_groups, used_rows)
                    tl.debug_barrier()
                    assigned_all = tl.load(
                        req_assigned_ptr + req_offs, mask=req_mask, other=0
                    )
                    in_grp = req_mask & (assigned_all == tag)
                    tl.store(
                        req_start_col_ptr + req_offs,
                        req_zeros + shared_cols,
                        mask=in_grp,
                    )
                    num_groups += 1
                else:
                    tl.debug_barrier()
                    assigned_all = tl.load(
                        req_assigned_ptr + req_offs, mask=req_mask, other=0
                    )
                    in_grp = req_mask & (assigned_all == tag)
                    tl.store(req_assigned_ptr + req_offs, req_zeros, mask=in_grp)


@triton.jit
def _qsa_mqa_shared_prefix_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    group_leader_ptr,
    group_cols_ptr,
    group_rows_ptr,
    group_nrows_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_cache_block,
    stride_cache_token,
    stride_cache_dim,
    stride_table_req,
    stride_table_page,
    stride_group_rows,
    stride_logits_row,
    num_rows,
    num_columns,
    num_pages,
    num_requests,
    score_divisor,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROWS: tl.constexpr,
    TILES_PER_PROG: tl.constexpr,
    STAGES: tl.constexpr,
    FP8: tl.constexpr,
    USE_PDL: tl.constexpr,
) -> None:
    """Score the shared prefix columns of each concurrent group in one pass over shared index keys.

    Preserves the exact 4-head ``(h0 + h1) + (h2 + h3)`` summation order and ``fba3c13e`` exact
    ``e4m3 -> f16`` dot on ``sm_89``/``sm_90`` (bit-exact with ``_qsa_mqa_paged_kernel``).
    """
    g = tl.program_id(0)
    nrows = tl.load(group_nrows_ptr + g)
    shared_cols = tl.load(group_cols_ptr + g)
    leader = tl.load(group_leader_ptr + g)
    num_col_tiles = tl.minimum(
        tl.cdiv(shared_cols, BLOCK_N), tl.cdiv(num_columns, BLOCK_N)
    )
    skip = (
        (nrows <= 0)
        | (leader < 0)
        | (leader >= num_requests)
        | (tl.program_id(1) * TILES_PER_PROG >= num_col_tiles)
    )
    if skip:
        return
    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    dims = tl.arange(0, BLOCK_D)
    lanes = tl.arange(0, ROWS)
    row_slot_ok = lanes < nrows
    rows = tl.load(
        group_rows_ptr + g.to(tl.int64) * stride_group_rows + lanes,
        mask=row_slot_ok,
        other=-1,
    )
    row_live = row_slot_ok & (rows >= 0) & (rows < num_rows)
    safe_rows = tl.maximum(rows, 0).to(tl.int64)

    q_rows = q_ptr + safe_rows[None, :] * stride_q_row + dims[:, None] * stride_q_dim
    q_mask = row_live[None, :] & (dims[:, None] < HEAD_DIM)
    query0 = tl.load(q_rows + 0 * stride_q_head, mask=q_mask, other=0)
    query1 = tl.load(q_rows + 1 * stride_q_head, mask=q_mask, other=0)
    query2 = tl.load(q_rows + 2 * stride_q_head, mask=q_mask, other=0)
    query3 = tl.load(q_rows + 3 * stride_q_head, mask=q_mask, other=0)
    if FP8:
        query0 = _e4m3_operand(query0)
        query1 = _e4m3_operand(query1)
        query2 = _e4m3_operand(query2)
        query3 = _e4m3_operand(query3)

    column_offsets = tl.arange(0, BLOCK_N)
    out_rows = logits_ptr + safe_rows[None, :] * stride_logits_row
    safe_leader = leader.to(tl.int64)
    chunks = tl.cdiv(num_col_tiles, TILES_PER_PROG)
    my_tiles = tl.cdiv(chunks - tl.program_id(1), tl.num_programs(1)) * TILES_PER_PROG
    if (chunks - 1 - tl.program_id(1)) % tl.num_programs(1) == 0:
        my_tiles -= chunks * TILES_PER_PROG - num_col_tiles
    for step in tl.range(0, my_tiles, num_stages=STAGES):
        col_tile = (
            tl.program_id(1) + step // TILES_PER_PROG * tl.num_programs(1)
        ) * TILES_PER_PROG + step % TILES_PER_PROG
        columns = col_tile * BLOCK_N + column_offsets
        live = columns < shared_cols
        logical_page = tl.minimum(columns // PAGE_SIZE, PAGE_TABLE_WIDTH - 1)
        page_offset = columns % PAGE_SIZE
        physical_page = tl.load(
            page_table_ptr
            + safe_leader * stride_table_req
            + logical_page * stride_table_page,
            mask=live,
            other=-1,
        )
        page_valid = live & (physical_page >= 0) & (physical_page < num_pages)
        safe_physical_page = tl.maximum(physical_page, 0).to(tl.int64)
        keys = tl.load(
            k_cache_ptr
            + safe_physical_page[:, None] * stride_cache_block
            + page_offset[:, None] * stride_cache_token
            + dims[None, :] * stride_cache_dim,
            mask=page_valid[:, None] & (dims[None, :] < HEAD_DIM),
            other=0,
            eviction_policy="evict_first",
        )
        if FP8:
            keys = _e4m3_operand(keys)
        s0 = tl.maximum(tl.dot(keys, query0, out_dtype=tl.float32), 0.0)
        s1 = tl.maximum(tl.dot(keys, query1, out_dtype=tl.float32), 0.0)
        s2 = tl.maximum(tl.dot(keys, query2, out_dtype=tl.float32), 0.0)
        s3 = tl.maximum(tl.dot(keys, query3, out_dtype=tl.float32), 0.0)
        score = ((s0 + s1) + (s2 + s3)) / score_divisor
        tl.store(
            out_rows + columns[:, None],
            tl.where(page_valid[:, None], score, -float("inf")),
            mask=row_live[None, :]
            & (columns[:, None] < shared_cols)
            & (columns[:, None] < num_columns),
        )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def qsa_plan_shared_prefix_cpu(
    block_table: torch.Tensor,
    sequence_lengths: torch.Tensor,
    query_positions: torch.Tensor,
    cmp_page_size: int,
    compress_ratio: int,
    rows_per_request: int = 1,
    min_shared_pages: int = SHARED_PREFIX_MIN_PAGES,
    min_scored: int = 0,
    block_n: int = 64,
    group_rows: int = SHARED_PREFIX_GROUP_ROWS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch CPU reference matching :func:`qsa_plan_shared_prefix` bit-for-bit."""
    bs, table_w = block_table.shape
    max_groups = max(1, bs // 2)
    req_start_col = torch.zeros(bs, dtype=torch.int32)
    group_leader = torch.full((max_groups,), -1, dtype=torch.int32)
    group_cols = torch.zeros(max_groups, dtype=torch.int32)
    group_rows_t = torch.full((max_groups, group_rows), -1, dtype=torch.int32)
    group_nrows = torch.zeros(max_groups, dtype=torch.int32)
    if bs < 2 or min_shared_pages <= 0 or min_shared_pages > table_w:
        return req_start_col, group_leader, group_cols, group_rows_t, group_nrows
    max_reqs_per_group = group_rows // rows_per_request
    if max_reqs_per_group < 2:
        return req_start_col, group_leader, group_cols, group_rows_t, group_nrows

    bt = block_table.tolist()
    sls = sequence_lengths.tolist()
    pos = query_positions.tolist()
    assigned = [False] * bs
    num_groups = 0

    def req_vis(r: int) -> tuple[int, int]:
        vs = [
            max(
                min(
                    (pos[r * rows_per_request + k] + 1) // compress_ratio,
                    sls[r] // compress_ratio,
                ),
                0,
            )
            for k in range(rows_per_request)
        ]
        return min(vs), max(vs)

    for leader in range(bs):
        if assigned[leader] or num_groups >= max_groups:
            continue
        min_vl, max_vl = req_vis(leader)
        cap_l = min(min_vl // cmp_page_size, table_w)
        if cap_l < min_shared_pages or max_vl <= min_scored:
            continue
        if bt[leader][0] < 0 or bt[leader][min_shared_pages - 1] < 0:
            continue
        cur_lcp = cap_l
        members = [leader]
        for cand in range(leader + 1, bs):
            if assigned[cand] or len(members) >= max_reqs_per_group:
                continue
            if (
                bt[cand][0] != bt[leader][0]
                or bt[cand][min_shared_pages - 1] != bt[leader][min_shared_pages - 1]
            ):
                continue
            min_vc, max_vc = req_vis(cand)
            cap_c = min(min_vc // cmp_page_size, table_w)
            scan_lim = min(cur_lcp, cap_c)
            if scan_lim < min_shared_pages or max_vc <= min_scored:
                continue
            lcp = scan_lim
            for p in range(scan_lim):
                if bt[leader][p] != bt[cand][p] or bt[leader][p] < 0:
                    lcp = p
                    break
            if lcp >= min_shared_pages:
                cur_lcp = lcp
                members.append(cand)
        if len(members) >= 2:
            shared_cols = ((cur_lcp * cmp_page_size) // block_n) * block_n
            if shared_cols > 0:
                group_leader[num_groups] = leader
                group_cols[num_groups] = shared_cols
                group_nrows[num_groups] = len(members) * rows_per_request
                idx = 0
                for m in members:
                    assigned[m] = True
                    req_start_col[m] = shared_cols
                    for k in range(rows_per_request):
                        group_rows_t[num_groups, idx] = m * rows_per_request + k
                        idx += 1
                num_groups += 1
    return req_start_col, group_leader, group_cols, group_rows_t, group_nrows


def qsa_plan_shared_prefix(
    block_table: torch.Tensor,
    sequence_lengths: torch.Tensor,
    query_positions: torch.Tensor,
    cmp_page_size: int,
    compress_ratio: int,
    rows_per_request: int = 1,
    min_shared_pages: int = SHARED_PREFIX_MIN_PAGES,
    min_scored: int = 0,
    buffers: tuple[torch.Tensor, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Plan shared-prefix scoring groups on device (zero CPU-GPU sync, CUDA-graph safe)."""
    bs, table_w = block_table.shape
    max_groups = max(1, bs // 2)
    group_rows = SHARED_PREFIX_GROUP_ROWS
    block_n = 64
    device = block_table.device

    if device.type != "cuda":
        return qsa_plan_shared_prefix_cpu(
            block_table,
            sequence_lengths,
            query_positions,
            cmp_page_size,
            compress_ratio,
            rows_per_request=rows_per_request,
            min_shared_pages=min_shared_pages,
            min_scored=min_scored,
            block_n=block_n,
            group_rows=group_rows,
        )

    if buffers is not None:
        (
            req_start_col,
            req_assigned,
            group_leader,
            group_cols,
            group_rows_t,
            group_nrows,
        ) = buffers
    else:
        req_start_col = torch.empty(bs, dtype=torch.int32, device=device)
        req_assigned = torch.empty(bs, dtype=torch.int32, device=device)
        group_leader = torch.empty(max_groups, dtype=torch.int32, device=device)
        group_cols = torch.empty(max_groups, dtype=torch.int32, device=device)
        group_rows_t = torch.empty(
            (max_groups, group_rows), dtype=torch.int32, device=device
        )
        group_nrows = torch.empty(max_groups, dtype=torch.int32, device=device)

    if bs < 2 or rows_per_request > group_rows // 2:
        req_start_col.zero_()
        group_leader.fill_(-1)
        group_cols.zero_()
        group_nrows.zero_()
        return req_start_col, group_leader, group_cols, group_rows_t, group_nrows

    _qsa_plan_shared_prefix_kernel[(1,)](
        block_table,
        sequence_lengths,
        query_positions,
        req_start_col,
        req_assigned,
        group_leader,
        group_cols,
        group_rows_t,
        group_nrows,
        block_table.stride(0),
        group_rows_t.stride(0),
        bs,
        min_shared_pages,
        min_scored,
        PAGE_TABLE_WIDTH=table_w,
        CMP_PAGE_SIZE=cmp_page_size,
        COMPRESS_RATIO=compress_ratio,
        BLOCK_N=block_n,
        ROWS_PER_REQ=rows_per_request,
        ROWS_PER_REQ_PAD=triton.next_power_of_2(rows_per_request),
        GROUP_ROWS=group_rows,
        MAX_GROUPS=max_groups,
        MAX_GROUPS_PAD=triton.next_power_of_2(max_groups),
        MAX_REQS_PAD=triton.next_power_of_2(bs),
        SCAN_PAGES=128,
        num_warps=1,
    )
    return req_start_col, group_leader, group_cols, group_rows_t, group_nrows


def qsa_mqa_shared_prefix(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    group_leader: torch.Tensor,
    group_cols: torch.Tensor,
    group_rows: torch.Tensor,
    group_nrows: torch.Tensor,
    logits: torch.Tensor,
    score_scale: float | None = None,
) -> torch.Tensor:
    """Score the shared prefix columns of concurrent groups (exact 4-head sm_89 dot)."""
    if q.ndim != 3 or q.shape[1] != 4 or q.shape[2] <= 0:
        raise ValueError("QSA shared-prefix scoring needs a [rows, 4, head_dim] query")
    if k_cache.ndim != 4 or k_cache.shape[2] != 1 or k_cache.shape[3] != q.shape[2]:
        raise ValueError(
            "QSA cache must be [pages, page_size, 1, head_dim] matching the query"
        )
    max_groups = group_leader.shape[0]
    columns = logits.shape[1]
    if not q.shape[0] or not columns or not max_groups:
        return logits
    score_divisor = math.sqrt(q.shape[2]) if score_scale is None else score_scale
    BLOCK_N = 64
    fp8 = k_cache.dtype == torch.uint8
    BLOCK_D = max(32 if fp8 else 16, triton.next_power_of_2(q.shape[2]))
    tiles_per_program = 1
    chunks = triton.cdiv(columns, BLOCK_N * tiles_per_program)
    programs = min(
        chunks,
        triton.cdiv(DECODE_PROGRAMS_PER_SM * sm_count(q.device.index), max_groups),
    )
    pdl = pdl_enabled()
    _qsa_mqa_shared_prefix_kernel[(max_groups, programs)](
        q,
        k_cache,
        page_table,
        group_leader,
        group_cols,
        group_rows,
        group_nrows,
        logits,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(3),
        page_table.stride(0),
        page_table.stride(1),
        group_rows.stride(0),
        logits.stride(0),
        q.shape[0],
        columns,
        k_cache.shape[0],
        page_table.shape[0],
        float(score_divisor),
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=page_table.shape[1],
        HEAD_DIM=q.shape[2],
        BLOCK_N=BLOCK_N,
        BLOCK_D=BLOCK_D,
        ROWS=group_rows.shape[1],
        TILES_PER_PROG=tiles_per_program,
        STAGES=2,
        FP8=fp8,
        USE_PDL=pdl,
        num_warps=2,
        **({"launch_pdl": True} if pdl else {}),
    )
    return logits


__all__ = [
    "MAX_ROWS_PER_REQUEST",
    "SHARED_PREFIX_GROUP_ROWS",
    "SHARED_PREFIX_MIN_PAGES",
    "qsa_mqa_paged",
    "qsa_mqa_paged_rows",
    "qsa_mqa_shared_prefix",
    "qsa_plan_shared_prefix",
    "qsa_plan_shared_prefix_cpu",
    "qsa_score_tile_map",
]
