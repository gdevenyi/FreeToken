"""QSA block selection: exact top-k over the indexer scores, expanded to token indices, in one kernel.

Tie rule: a higher score wins; among equal scores the lower block wins. Winners are written in
ascending block order, so the output is a pure function of the scores. Each winner expands to its
``ratio`` tokens, then the causal tail of the open group follows, -1 padded to the output width.

One program per row radix-selects on the monotone uint32 image of the fp32 scores: ``RADIX``-bit
passes, each a histogram of the columns that still match the fixed prefix, then one rank pass
that emits the winners. A row with no more visible blocks than the budget keeps all of them and
never reads its scores, so the score kernel skips it.

A row wider than ``SELECT_CHUNK`` splits: program ``(row, s)`` writes the top-k of chunk ``s`` as
``(key, block)`` candidates, and the last program of the row to finish selects over their union.
A global winner beats at most k-1 blocks, so it is in its own chunk's top-k and the union is
exact; candidates stay in block order, so ties still go to the lowest block. The grid is sized
from the buffer width, which is fixed when a graph is captured; programs past a row's visible
blocks exit at once.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from freetoken.env import ENV
from freetoken.kernel.triton.bf16_linear import pdl_enabled

# Shared with kernel/triton/dsv41/topk.py.
_RADIX = 5
_BINS = 1 << _RADIX
_PASSES = -(-32 // _RADIX)

# tl.histogram costs the same at 256 bins as at 32 on these tiles, so 8-bit digits halve the passes.
SELECT_RADIX = 8
SELECT_BINS = 1 << SELECT_RADIX
SELECT_PASSES = 32 // SELECT_RADIX
# Widest tile one program keeps in registers; wider rows split into chunks of this width.
SELECT_CHUNK = 8192
# The merge keeps up to this many candidates resident and streams past it (rows over ~512K tokens).
MERGE_RESIDENT = 8192
SELECT_WARPS = 16


@triton.jit
def _monotone_key(value):
    """fp32 -> uint32 with the float order preserved; key 0 is reserved for a dead column."""
    bits = value.to(tl.uint32, bitcast=True)
    return tl.where((bits >> 31) == 0, bits | 0x80000000, ~bits)


@triton.jit
def _load_keys(logits_row, columns, limit):
    live = columns < limit
    value = tl.load(logits_row + columns, mask=live, other=-float("inf"))
    return tl.where(live & (value > -float("inf")), _monotone_key(value), 0)


@triton.jit
def _narrow(hist, prefix, keep, k_rem, shift, BINS: tl.constexpr):
    """One radix step: pin the digit at ``shift`` and report whether the range is settled."""
    bins = tl.arange(0, BINS)
    # Lowest bin whose strictly-greater bins no longer cover k_rem holds the k_rem-th key;
    # `above` falls with the bin id, so the predicate is an upper set.
    above = tl.sum(hist) - tl.cumsum(hist, axis=0)
    inside = above < k_rem
    bin_id = tl.min(tl.where(inside, bins, BINS - 1))
    hit = bins == bin_id
    prefix |= bin_id.to(tl.uint32) << shift
    keep |= tl.full((), BINS - 1, tl.uint32) << shift
    k_rem -= tl.sum(tl.where(hit, above, 0))
    # The whole bin fits: `prefix` is a lower bound, the ties below it all win.
    return prefix, keep, k_rem, k_rem == tl.sum(tl.where(hit, hist, 0))


@triton.jit
def _resident_prefix(
    key, k_eff, BINS: tl.constexpr, RADIX: tl.constexpr, PASSES: tl.constexpr
):
    """Radix-select a register-resident tile; returns the winning key range and its tie budget."""
    # Invariant per pass: `k_rem` winners are still to be found inside the key range that
    # `prefix` pins on the `keep` bits, and every key above that range is already a winner.
    prefix = tl.zeros((), tl.uint32)
    keep = tl.zeros((), tl.uint32)
    k_rem = k_eff
    settled = False
    for step in tl.static_range(PASSES):
        shift = RADIX * (PASSES - 1 - step)
        if not settled:
            hist = tl.histogram(
                ((key >> shift) & (BINS - 1)).to(tl.int32),
                BINS,
                mask=(key != 0) & ((key & keep) == prefix),
            )
            prefix, keep, k_rem, settled = _narrow(
                hist, prefix, keep, k_rem, shift, BINS
            )
    return prefix, tl.where(settled, k_eff, k_rem)


@triton.jit
def _resident_prefix_hist12(key, k_eff):
    """1-pass 12-bit top histogram (4096 bins, 16 KiB SMEM) + at most two 10-bit refinements.

    Because QSA block scores are non-negative fp32 values, the top 12 bits of the monotone uint32
    key cover sign + all 8 exponent bits + top 3 mantissa bits, pinning the threshold bin in one
    pass and exiting early whenever the bin boundary is exact or all keys in the bin share one value.
    Exact bit-for-bit tie-breaking (lowest block wins) matches ``_resident_prefix``.
    """
    u32_zero = tl.zeros((), tl.uint32)
    u32_max = tl.full((), 0xFFFFFFFF, tl.uint32)
    prefix = u32_zero
    keep = u32_zero
    k_rem = k_eff
    ties = k_eff
    done = False
    if k_eff <= 0:
        prefix = u32_max
        ties = tl.zeros((), tl.int32)
        done = True
    if not done:
        hist12 = tl.histogram(((key >> 20) & 0xFFF).to(tl.int32), 4096, mask=key != 0)
        if tl.sum(hist12) <= k_eff:
            done = True
        else:
            prefix, keep, k_rem, exact_bin = _narrow(
                hist12, prefix, keep, k_rem, 20, 4096
            )
            if exact_bin:
                done = True
            else:
                in_bin = (key != 0) & ((key & keep) == prefix)
                bmin = tl.min(tl.where(in_bin, key, u32_max), axis=0)
                bmax = tl.max(tl.where(in_bin, key, u32_zero), axis=0)
                if bmin == bmax:
                    prefix = bmin
                    ties = k_rem
                    done = True
    if not done:
        in_bin = (key != 0) & ((key & keep) == prefix)
        hist10_hi = tl.histogram(((key >> 10) & 0x3FF).to(tl.int32), 1024, mask=in_bin)
        prefix, keep, k_rem, exact_bin = _narrow(
            hist10_hi, prefix, keep, k_rem, 10, 1024
        )
        if exact_bin:
            done = True
        else:
            in_bin = (key != 0) & ((key & keep) == prefix)
            bmin = tl.min(tl.where(in_bin, key, u32_max), axis=0)
            bmax = tl.max(tl.where(in_bin, key, u32_zero), axis=0)
            if bmin == bmax:
                prefix = bmin
                ties = k_rem
                done = True
    if not done:
        in_bin = (key != 0) & ((key & keep) == prefix)
        hist10_lo = tl.histogram((key & 0x3FF).to(tl.int32), 1024, mask=in_bin)
        prefix, keep, k_rem, exact_bin = _narrow(
            hist10_lo, prefix, keep, k_rem, 0, 1024
        )
        ties = tl.where(exact_bin, k_eff, k_rem)
    return prefix, ties


@triton.jit
def _tile_ranks(key, prefix, ties, above_base, equal_base):
    """Rank every winner of one tile, and carry the running counts past it.

    One packed cumsum carries both: keys above the threshold in the low half, keys equal to it
    in the high half, so a winner's rank is ``above_before + min(equal_before, ties)``."""
    greater = ((key > prefix) & (key != 0)).to(tl.int32)
    equal = ((key == prefix) & (key != 0)).to(tl.int32)
    packed = greater | (equal << 16)
    before = tl.cumsum(packed, axis=0) - packed
    rank_equal = equal_base + (before >> 16)
    take = (greater == 1) | ((equal == 1) & (rank_equal < ties))
    rank = above_base + (before & 0xFFFF) + tl.minimum(rank_equal, ties)
    total = tl.sum(packed)
    return rank, take, above_base + (total & 0xFFFF), equal_base + (total >> 16)


@triton.jit
def emit_tokens(
    out_row, rank, take, block, seq_len, TOP_K: tl.constexpr, RATIO: tl.constexpr
):
    """Write each winner's tokens at its rank; tokens at or past ``seq_len`` read -1."""
    write = take & (rank < TOP_K)
    for offset in tl.static_range(RATIO):
        token = block * RATIO + offset
        tl.store(
            out_row + rank * RATIO + offset,
            tl.where(token < seq_len, token, -1),
            mask=write,
        )


@triton.jit
def select_tile(
    key,
    block,
    k_eff,
    out_row,
    seq_len,
    TOP_K: tl.constexpr,
    RATIO: tl.constexpr,
    BINS: tl.constexpr,
    RADIX: tl.constexpr,
    PASSES: tl.constexpr,
    USE_HIST12: tl.constexpr = False,
):
    """Top ``k_eff`` of one resident tile, expanded into ``out_row``; returns how many it wrote."""
    if USE_HIST12:
        prefix, ties = _resident_prefix_hist12(key, k_eff)
    else:
        prefix, ties = _resident_prefix(key, k_eff, BINS, RADIX, PASSES)
    rank, take, above, equal = _tile_ranks(key, prefix, ties, 0, 0)
    emit_tokens(out_row, rank, take, block, seq_len, TOP_K, RATIO)
    return above + tl.minimum(equal, ties)


@triton.jit
def select_logits(
    logits_row,
    limit,
    k_eff,
    out_row,
    seq_len,
    TILE: tl.constexpr,
    TOP_K: tl.constexpr,
    RATIO: tl.constexpr,
    BINS: tl.constexpr,
    RADIX: tl.constexpr,
    PASSES: tl.constexpr,
    USE_HIST12: tl.constexpr = False,
):
    blocks = tl.arange(0, TILE)
    key = _load_keys(logits_row, blocks, limit)
    return select_tile(
        key,
        blocks,
        k_eff,
        out_row,
        seq_len,
        TOP_K,
        RATIO,
        BINS,
        RADIX,
        PASSES,
        USE_HIST12,
    )


@triton.jit
def select_candidates(
    key_row,
    block_row,
    count,
    k_eff,
    out_row,
    seq_len,
    TILE: tl.constexpr,
    TOP_K: tl.constexpr,
    RATIO: tl.constexpr,
    BINS: tl.constexpr,
    RADIX: tl.constexpr,
    PASSES: tl.constexpr,
    USE_HIST12: tl.constexpr = False,
):
    # NOTE: .cg, since other programs of the row wrote these and L1 may hold stale lines
    slots = tl.arange(0, TILE)
    live = slots < count
    key = tl.load(key_row + slots, mask=live, other=0, cache_modifier=".cg").to(
        tl.uint32, bitcast=True
    )
    block = tl.load(block_row + slots, mask=live, other=-1, cache_modifier=".cg")
    return select_tile(
        key,
        block,
        k_eff,
        out_row,
        seq_len,
        TOP_K,
        RATIO,
        BINS,
        RADIX,
        PASSES,
        USE_HIST12,
    )


@triton.jit
def select_candidates_streamed(
    key_row,
    block_row,
    count,
    k_eff,
    out_row,
    seq_len,
    TILE: tl.constexpr,
    TOP_K: tl.constexpr,
    RATIO: tl.constexpr,
    BINS: tl.constexpr,
    RADIX: tl.constexpr,
    PASSES: tl.constexpr,
    USE_HIST12: tl.constexpr = False,
):
    """``select_candidates`` for more candidates than one tile holds: every pass re-reads them."""
    slots = tl.arange(0, TILE)
    tiles = tl.cdiv(count, TILE)
    u32_zero = tl.zeros((), tl.uint32)
    u32_max = tl.full((), 0xFFFFFFFF, tl.uint32)
    prefix = u32_zero
    keep = u32_zero
    k_rem = k_eff
    if USE_HIST12:
        ties = k_eff
        done = False
        if k_eff <= 0:
            prefix = u32_max
            ties = tl.zeros((), tl.int32)
            done = True
        if not done:
            hist12 = tl.zeros((4096,), tl.int32)
            for tile in range(tiles):
                index = tile * TILE + slots
                key = tl.load(
                    key_row + index, mask=index < count, other=0, cache_modifier=".cg"
                ).to(tl.uint32, bitcast=True)
                hist12 += tl.histogram(
                    ((key >> 20) & 0xFFF).to(tl.int32), 4096, mask=key != 0
                )
            if tl.sum(hist12) <= k_eff:
                done = True
            else:
                prefix, keep, k_rem, exact_bin = _narrow(
                    hist12, prefix, keep, k_rem, 20, 4096
                )
                if exact_bin:
                    done = True
        if not done:
            hist10_hi = tl.zeros((1024,), tl.int32)
            bmin = u32_max
            bmax = u32_zero
            for tile in range(tiles):
                index = tile * TILE + slots
                key = tl.load(
                    key_row + index, mask=index < count, other=0, cache_modifier=".cg"
                ).to(tl.uint32, bitcast=True)
                in_bin = (key != 0) & ((key & keep) == prefix)
                bmin = tl.minimum(bmin, tl.min(tl.where(in_bin, key, u32_max), axis=0))
                bmax = tl.maximum(bmax, tl.max(tl.where(in_bin, key, u32_zero), axis=0))
                hist10_hi += tl.histogram(
                    ((key >> 10) & 0x3FF).to(tl.int32), 1024, mask=in_bin
                )
            if bmin == bmax:
                prefix = bmin
                ties = k_rem
                done = True
            else:
                prefix, keep, k_rem, exact_bin = _narrow(
                    hist10_hi, prefix, keep, k_rem, 10, 1024
                )
                if exact_bin:
                    done = True
        if not done:
            hist10_lo = tl.zeros((1024,), tl.int32)
            bmin = u32_max
            bmax = u32_zero
            for tile in range(tiles):
                index = tile * TILE + slots
                key = tl.load(
                    key_row + index, mask=index < count, other=0, cache_modifier=".cg"
                ).to(tl.uint32, bitcast=True)
                in_bin = (key != 0) & ((key & keep) == prefix)
                bmin = tl.minimum(bmin, tl.min(tl.where(in_bin, key, u32_max), axis=0))
                bmax = tl.maximum(bmax, tl.max(tl.where(in_bin, key, u32_zero), axis=0))
                hist10_lo += tl.histogram((key & 0x3FF).to(tl.int32), 1024, mask=in_bin)
            if bmin == bmax:
                prefix = bmin
                ties = k_rem
            else:
                prefix, keep, k_rem, exact_bin = _narrow(
                    hist10_lo, prefix, keep, k_rem, 0, 1024
                )
                ties = tl.where(exact_bin, k_eff, k_rem)
    else:
        settled = False
        for step in tl.static_range(PASSES):
            shift = RADIX * (PASSES - 1 - step)
            if not settled:
                hist = tl.zeros((BINS,), tl.int32)
                for tile in range(tiles):
                    index = tile * TILE + slots
                    key = tl.load(
                        key_row + index,
                        mask=index < count,
                        other=0,
                        cache_modifier=".cg",
                    )
                    key = key.to(tl.uint32, bitcast=True)
                    hist += tl.histogram(
                        ((key >> shift) & (BINS - 1)).to(tl.int32),
                        BINS,
                        mask=(key != 0) & ((key & keep) == prefix),
                    )
                prefix, keep, k_rem, settled = _narrow(
                    hist, prefix, keep, k_rem, shift, BINS
                )
        ties = tl.where(settled, k_eff, k_rem)
    above = 0
    equal = 0
    for tile in range(tiles):
        index = tile * TILE + slots
        live = index < count
        key = tl.load(key_row + index, mask=live, other=0, cache_modifier=".cg").to(
            tl.uint32, bitcast=True
        )
        block = tl.load(block_row + index, mask=live, other=-1, cache_modifier=".cg")
        rank, take, above, equal = _tile_ranks(key, prefix, ties, above, equal)
        emit_tokens(out_row, rank, take, block, seq_len, TOP_K, RATIO)
    return above + tl.minimum(equal, ties)


@triton.jit
def write_candidates(
    key,
    block,
    k_eff,
    key_out,
    block_out,
    TOP_K: tl.constexpr,
    PAD_K: tl.constexpr,
    BINS: tl.constexpr,
    RADIX: tl.constexpr,
    PASSES: tl.constexpr,
    USE_HIST12: tl.constexpr = False,
):
    """A chunk's top-k as ranked ``(key, block)`` candidates; key 0 marks an empty slot."""
    if USE_HIST12:
        prefix, ties = _resident_prefix_hist12(key, k_eff)
    else:
        prefix, ties = _resident_prefix(key, k_eff, BINS, RADIX, PASSES)
    rank, take, above, equal = _tile_ranks(key, prefix, ties, 0, 0)
    write = take & (rank < TOP_K)
    tl.store(key_out + rank, key.to(tl.int32, bitcast=True), mask=write)
    tl.store(block_out + rank, block, mask=write)
    written = above + tl.minimum(equal, ties)
    pad = tl.arange(0, PAD_K)
    tl.store(key_out + pad, 0, mask=(pad >= written) & (pad < TOP_K))


@triton.jit
def finish_row(
    out_row,
    emitted,
    expanded_blocks,
    position,
    seq_len,
    RATIO: tl.constexpr,
    OUT_WIDTH: tl.constexpr,
    OUT_BLOCK: tl.constexpr,
    WRITE_COUNT: tl.constexpr = False,
):
    """Everything after the emitted tokens: -1 for unfilled ranks, the open group's causal tail, -1 padding."""
    tail_start = ((position + 1) // RATIO) * RATIO
    tail_count = position + 1 - tail_start
    expanded = expanded_blocks * RATIO
    for start in tl.static_range(0, OUT_WIDTH, OUT_BLOCK):
        column = start + tl.arange(0, OUT_BLOCK)
        tail_offset = column - expanded
        token = tail_start + tail_offset
        is_tail = (tail_offset >= 0) & (tail_offset < tail_count) & (token < seq_len)
        tl.store(
            out_row + column,
            tl.where(is_tail, token, -1),
            mask=(column >= emitted * RATIO) & (column < OUT_WIDTH),
        )
    if WRITE_COUNT:
        valid_tail = tl.minimum(
            tl.maximum(seq_len - tail_start, 0),
            tl.minimum(tail_count, RATIO - 1),
        )
        count = tl.where(seq_len > 0, tl.minimum(expanded + valid_tail, OUT_WIDTH), 0)
        tl.store(out_row + OUT_WIDTH, count.to(tl.int32))


@triton.jit
def qsa_select_kernel(
    logits_ptr,
    block_table_ptr,
    token_to_req_ptr,
    positions_ptr,
    seq_lens_ptr,
    out_ptr,
    candidates_ptr,
    stride_logits_row,
    stride_table_req,
    stride_out_row,
    stride_candidates_row,
    num_columns,
    num_pages,
    num_requests,
    TOP_K: tl.constexpr,
    PAD_K: tl.constexpr,
    RATIO: tl.constexpr,
    OUT_WIDTH: tl.constexpr,
    OUT_BLOCK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    CHUNK: tl.constexpr,
    SPLITS: tl.constexpr,
    MERGE_RESIDENT: tl.constexpr,
    BINS: tl.constexpr,
    RADIX: tl.constexpr,
    PASSES: tl.constexpr,
    USE_PDL: tl.constexpr,
    WRITE_COUNT: tl.constexpr = False,
    USE_HIST12: tl.constexpr = False,
) -> None:
    tl.static_assert(
        CHUNK <= 0xFFFF and MERGE_RESIDENT <= 0xFFFF,
        "packed cumsum keeps 16 bits per half",
    )
    tl.static_assert(TOP_K <= CHUNK, "a chunk must hold its own top-k")
    row = tl.program_id(0)
    split = tl.program_id(1)
    request = tl.load(token_to_req_ptr + row)
    request_ok = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    seq_len = tl.load(seq_lens_ptr + safe_request, mask=request_ok, other=0)
    position = tl.load(positions_ptr + row)
    visible = tl.maximum(tl.minimum((position + 1) // RATIO, seq_len // RATIO), 0)
    limit = tl.minimum(visible, num_columns)
    k_eff = tl.minimum(limit, TOP_K)
    chunks = tl.cdiv(limit, CHUNK)
    if split > 0 and split >= chunks:
        return
    row64 = row.to(tl.int64)
    out_row = out_ptr + row64 * stride_out_row
    logits_row = logits_ptr + row64 * stride_logits_row

    if chunks <= 1:
        if limit <= TOP_K:
            # Every visible block wins and the scores are never read (the score kernel skips
            # such rows); a block on an invalid page is dropped, as its -inf score would be.
            blocks = tl.arange(0, PAD_K)
            inside = blocks < limit
            page = tl.load(
                block_table_ptr
                + safe_request.to(tl.int64) * stride_table_req
                + tl.minimum(blocks // PAGE_SIZE, TABLE_WIDTH - 1),
                mask=inside,
                other=-1,
            )
            alive = inside & (page >= 0) & (page < num_pages)
            flags = alive.to(tl.int32)
            if USE_PDL:
                tl.extra.cuda.gdc_wait()
            emit_tokens(
                out_row,
                tl.cumsum(flags, axis=0) - flags,
                alive,
                blocks,
                seq_len,
                TOP_K,
                RATIO,
            )
            emitted = tl.sum(flags)
        else:
            if USE_PDL:
                tl.extra.cuda.gdc_wait()
            # A resident tile costs its full width, so a short row takes a narrower one.
            if limit <= 1024:
                emitted = select_logits(
                    logits_row,
                    limit,
                    k_eff,
                    out_row,
                    seq_len,
                    1024,
                    TOP_K,
                    RATIO,
                    BINS,
                    RADIX,
                    PASSES,
                    USE_HIST12,
                )
            elif limit <= 4096:
                emitted = select_logits(
                    logits_row,
                    limit,
                    k_eff,
                    out_row,
                    seq_len,
                    4096,
                    TOP_K,
                    RATIO,
                    BINS,
                    RADIX,
                    PASSES,
                    USE_HIST12,
                )
            else:
                emitted = select_logits(
                    logits_row,
                    limit,
                    k_eff,
                    out_row,
                    seq_len,
                    CHUNK,
                    TOP_K,
                    RATIO,
                    BINS,
                    RADIX,
                    PASSES,
                    USE_HIST12,
                )
        finish_row(
            out_row,
            emitted,
            tl.minimum(visible, TOP_K),
            position,
            seq_len,
            RATIO,
            OUT_WIDTH,
            OUT_BLOCK,
            WRITE_COUNT,
        )
    else:
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        base = split * CHUNK
        count = tl.minimum(limit - base, CHUNK)
        blocks = tl.arange(0, CHUNK)
        key = _load_keys(logits_row + base, blocks, count)
        key_row = candidates_ptr + row64 * stride_candidates_row
        block_row = key_row + SPLITS * TOP_K
        counter = key_row + 2 * SPLITS * TOP_K
        write_candidates(
            key,
            base + blocks,
            tl.minimum(count, TOP_K),
            key_row + split * TOP_K,
            block_row + split * TOP_K,
            TOP_K,
            PAD_K,
            BINS,
            RADIX,
            PASSES,
            USE_HIST12,
        )
        tl.debug_barrier()
        if tl.atomic_add(counter, 1, sem="acq_rel", scope="gpu") == chunks - 1:
            candidates = chunks * TOP_K
            if candidates <= 1024:
                emitted = select_candidates(
                    key_row,
                    block_row,
                    candidates,
                    k_eff,
                    out_row,
                    seq_len,
                    1024,
                    TOP_K,
                    RATIO,
                    BINS,
                    RADIX,
                    PASSES,
                    USE_HIST12,
                )
            elif candidates <= 4096:
                emitted = select_candidates(
                    key_row,
                    block_row,
                    candidates,
                    k_eff,
                    out_row,
                    seq_len,
                    4096,
                    TOP_K,
                    RATIO,
                    BINS,
                    RADIX,
                    PASSES,
                    USE_HIST12,
                )
            elif candidates <= MERGE_RESIDENT:
                emitted = select_candidates(
                    key_row,
                    block_row,
                    candidates,
                    k_eff,
                    out_row,
                    seq_len,
                    MERGE_RESIDENT,
                    TOP_K,
                    RATIO,
                    BINS,
                    RADIX,
                    PASSES,
                    USE_HIST12,
                )
            else:
                emitted = select_candidates_streamed(
                    key_row,
                    block_row,
                    candidates,
                    k_eff,
                    out_row,
                    seq_len,
                    MERGE_RESIDENT,
                    TOP_K,
                    RATIO,
                    BINS,
                    RADIX,
                    PASSES,
                    USE_HIST12,
                )
            finish_row(
                out_row,
                emitted,
                tl.minimum(visible, TOP_K),
                position,
                seq_len,
                RATIO,
                OUT_WIDTH,
                OUT_BLOCK,
                WRITE_COUNT,
            )
            # the next launch counts from zero again
            tl.atomic_xchg(counter, 0, sem="relaxed", scope="gpu")
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def qsa_select_splits(columns: int) -> int:
    """Programs per row of a ``columns``-wide score buffer."""
    return max(1, triton.cdiv(columns, SELECT_CHUNK))


def qsa_select_scratch_width(columns: int, top_k: int) -> int:
    """int32 columns of scratch per row: the split candidates' keys and blocks, then one counter. 0 when unsplit."""
    splits = qsa_select_splits(columns)
    return 0 if splits == 1 else 2 * splits * top_k + 1


def qsa_select(
    logits: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    num_pages: int,
    page_size: int,
    compress_ratio: int,
    token_topk: int,
    out: torch.Tensor,
    scratch: torch.Tensor | None = None,
    use_hist12: bool | None = None,
) -> torch.Tensor:
    """Each row's selected token indices: the top ``token_topk // compress_ratio`` complete visible blocks, expanded, then the open group's causal tail.

    ``logits`` must hold the block scores of the rows with more visible blocks than the budget (the
    score kernel's ``min_scored``); the other rows keep every block on a valid page of
    ``block_table`` (``num_pages`` pages of ``page_size`` blocks) and their scores are not read.
    ``scratch`` has ``qsa_select_scratch_width`` int32 columns per row; its last column holds the
    split counters, which must start at zero and are back at zero after every launch.
    """
    if token_topk % compress_ratio:
        raise ValueError("QSA token top-k must be divisible by compression ratio")
    top_k = token_topk // compress_ratio
    rows, columns = logits.shape
    out_width = token_topk + compress_ratio - 1
    if out.dtype != torch.int32 or out.stride(1) != 1:
        raise ValueError(f"QSA selection output must be int32 [{rows}, {out_width}]")
    if out.shape == (rows, out_width):
        write_count = False
    elif out.shape == (rows, out_width + 1):
        write_count = True
    else:
        raise ValueError(f"QSA selection output must be int32 [{rows}, {out_width}]")
    if logits.dtype != torch.float32 or logits.stride(1) != 1:
        raise ValueError("QSA selection takes row-contiguous fp32 logits")
    if token_to_req.shape != (rows,) or query_positions.shape != (rows,):
        raise ValueError("QSA request mapping and positions must match the logits rows")
    if sequence_lengths.shape != (block_table.shape[0],) or block_table.stride(1) != 1:
        raise ValueError("QSA sequence lengths must match page-table requests")
    if not rows:
        return out
    splits = qsa_select_splits(columns)
    width = qsa_select_scratch_width(columns, top_k)
    if width:
        if scratch is None:
            scratch = torch.zeros(
                (rows, width), dtype=torch.int32, device=logits.device
            )
        elif (
            scratch.dtype != torch.int32
            or scratch.shape[0] < rows
            or scratch.shape[1] != width
            or scratch.stride(1) != 1
        ):
            raise ValueError(
                f"QSA selection needs an int32 scratch of [>= {rows}, {width}], got {tuple(scratch.shape)}"
            )
        candidates = scratch
    else:
        candidates = out
    pdl = pdl_enabled()
    hist12 = bool(ENV.QSA_HIST_TOPK.value) if use_hist12 is None else bool(use_hist12)
    qsa_select_kernel[(rows, splits)](
        logits,
        block_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        out,
        candidates,
        logits.stride(0),
        block_table.stride(0),
        out.stride(0),
        candidates.stride(0),
        columns,
        num_pages,
        block_table.shape[0],
        TOP_K=top_k,
        PAD_K=triton.next_power_of_2(top_k),
        RATIO=compress_ratio,
        OUT_WIDTH=out_width,
        OUT_BLOCK=1024,
        PAGE_SIZE=page_size,
        TABLE_WIDTH=block_table.shape[1],
        CHUNK=SELECT_CHUNK,
        SPLITS=splits,
        MERGE_RESIDENT=MERGE_RESIDENT,
        BINS=SELECT_BINS,
        RADIX=SELECT_RADIX,
        PASSES=SELECT_PASSES,
        USE_PDL=pdl,
        WRITE_COUNT=write_count,
        USE_HIST12=hist12,
        num_warps=SELECT_WARPS,
        num_stages=1,
        **({"launch_pdl": True} if pdl else {}),
    )
    return out


def hist12_select_prefix_cpu(values: torch.Tensor, k_eff: int) -> tuple[int, int, int]:
    """Pure-Python/PyTorch CPU mirror of ``_resident_prefix_hist12`` for deterministic verification.

    Returns ``(prefix_u32, ties, passes_used)`` where ``prefix_u32`` and ``ties`` feed the exact
    same rank rule as ``_tile_ranks`` (higher score wins; ties go to lower block index).
    """
    if k_eff <= 0:
        return 0xFFFFFFFF, 0, 0
    vals = values.to(torch.float32)
    bits = vals.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    valid = vals > -float("inf")
    keys = torch.where(
        valid,
        torch.where((bits >> 31) == 0, bits | 0x80000000, (~bits) & 0xFFFFFFFF),
        torch.zeros_like(bits),
    )

    def narrow(
        hist: torch.Tensor, prefix: int, keep: int, k_rem: int, shift: int, nbins: int
    ):
        above = int(hist.sum().item()) - torch.cumsum(hist, dim=0)
        inside = above < k_rem
        bins = torch.arange(nbins, dtype=torch.int64)
        bin_id = int(
            torch.where(inside, bins, torch.full_like(bins, nbins - 1)).min().item()
        )
        prefix |= bin_id << shift
        keep |= (nbins - 1) << shift
        k_rem -= int(above[bin_id].item())
        exact = k_rem == int(hist[bin_id].item())
        return prefix, keep, k_rem, exact

    nz = keys != 0
    if int(nz.sum().item()) <= k_eff:
        return 0, k_eff, 1

    # Pass 1: 12-bit top histogram (4096 bins)
    hist12 = torch.bincount(((keys[nz] >> 20) & 0xFFF).to(torch.int64), minlength=4096)
    prefix, keep, k_rem, exact = narrow(hist12, 0, 0, k_eff, 20, 4096)
    if exact:
        return prefix, k_eff, 1
    in_bin = nz & ((keys & keep) == prefix)
    bmin = int(keys[in_bin].min().item())
    bmax = int(keys[in_bin].max().item())
    if bmin == bmax:
        return bmin, k_rem, 1

    # Pass 2: 10-bit mid histogram (1024 bins)
    hist10_hi = torch.bincount(
        ((keys[in_bin] >> 10) & 0x3FF).to(torch.int64), minlength=1024
    )
    prefix, keep, k_rem, exact = narrow(hist10_hi, prefix, keep, k_rem, 10, 1024)
    if exact:
        return prefix, k_eff, 2
    in_bin = nz & ((keys & keep) == prefix)
    bmin = int(keys[in_bin].min().item())
    bmax = int(keys[in_bin].max().item())
    if bmin == bmax:
        return bmin, k_rem, 2

    # Pass 3: 10-bit low histogram (1024 bins)
    hist10_lo = torch.bincount((keys[in_bin] & 0x3FF).to(torch.int64), minlength=1024)
    prefix, keep, k_rem, exact = narrow(hist10_lo, prefix, keep, k_rem, 0, 1024)
    return prefix, (k_eff if exact else k_rem), 3


__all__ = [
    "hist12_select_prefix_cpu",
    "qsa_select",
    "qsa_select_scratch_width",
    "qsa_select_splits",
]
