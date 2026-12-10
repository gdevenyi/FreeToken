"""Permutation-invariant Philox4x32 Gumbel-Max coupled speculative sampling (``FREETOKEN_GUMBEL_VERIFY``).

By the Gumbel-Max theorem, for i.i.d. ``G_v ~ Gumbel(0, 1)`` generated statelessly via 10-round
Philox4x32 from ``(seed, pos, token_id)``:

    argmax_{v: p(v) > 0} (ln p(v) + G_v)  ~  p

is exact (``KL = 0.0``) and permutation-invariant across TP sharding or candidate ordering.
Sharing the exact same ``(seed, pos)`` Philox key between the DFlash2 candidate selector and
target verification couples draft and target draws, boosting sampled acceptance rate while
preserving exact target distribution (``KL = 0.0``).

Greedy rows and explicitly seeded rows (``SamplingParams.seed is not None``) keep their exact
deterministic paths so ``spec-on == spec-off`` parity is preserved.

Reference: tessera ``engine/hooks/src/gumbel/mod.rs`` (``#2280``).
"""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING

import torch

from freetoken.env import ENV

if TYPE_CHECKING:
    from freetoken.engine.sample import BatchSamplingArgs, Sampler

PHILOX_M0 = 0xD2511F53
PHILOX_M1 = 0xCD9E8D57
PHILOX_W0 = 0x9E3779B9
PHILOX_W1 = 0xBB67AE85

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # noqa: BLE001
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


def gumbel_verify_enabled() -> bool:
    """Whether ``FREETOKEN_GUMBEL_VERIFY`` is active (default False)."""
    raw = os.getenv("FREETOKEN_GUMBEL_VERIFY")
    if raw is not None and raw.strip():
        return raw.strip().lower() in ("1", "true", "yes", "on")
    return bool(ENV.GUMBEL_VERIFY.value)


# ---------------------------------------------------------------------- exact scalar Philox4x32


def philox4x32_scalar(
    ctr0: int, ctr1: int, ctr2: int, ctr3: int, key0: int, key1: int
) -> tuple[int, int, int, int]:
    """Exact 10-round Philox4x32 reference matching tessera ``gumbel/mod.rs`` bit-for-bit."""
    c0, c1, c2, c3 = (
        ctr0 & 0xFFFFFFFF,
        ctr1 & 0xFFFFFFFF,
        ctr2 & 0xFFFFFFFF,
        ctr3 & 0xFFFFFFFF,
    )
    k0, k1 = key0 & 0xFFFFFFFF, key1 & 0xFFFFFFFF
    for _ in range(10):
        p0 = PHILOX_M0 * c0
        p1 = PHILOX_M1 * c2
        c0, c1, c2, c3 = (
            ((p1 >> 32) ^ c1 ^ k0) & 0xFFFFFFFF,
            p1 & 0xFFFFFFFF,
            ((p0 >> 32) ^ c3 ^ k1) & 0xFFFFFFFF,
            p0 & 0xFFFFFFFF,
        )
        k0 = (k0 + PHILOX_W0) & 0xFFFFFFFF
        k1 = (k1 + PHILOX_W1) & 0xFFFFFFFF
    return c0, c1, c2, c3


def philox_uniform_scalar(seed: int, pos: int, token_id: int) -> float:
    """Open-interval uniform in ``(0, 1)`` from 10-round Philox4x32(``[id, pos_lo, pos_hi, 0]``, ``seed``)."""
    out0, out1, _, _ = philox4x32_scalar(
        token_id & 0xFFFFFFFF,
        pos & 0xFFFFFFFF,
        (pos >> 32) & 0xFFFFFFFF,
        0,
        seed & 0xFFFFFFFF,
        (seed >> 32) & 0xFFFFFFFF,
    )
    bits = ((out0 << 20) ^ (out1 >> 12)) & ((1 << 52) - 1)
    return (bits + 0.5) * (1.0 / float(1 << 52))


def philox_gumbel_scalar(seed: int, pos: int, token_id: int) -> float:
    """Exact i.i.d. ``Gumbel(0, 1)`` variate ``-ln(-ln(U))``."""
    u = philox_uniform_scalar(seed, pos, token_id)
    return -math.log(-math.log(u))


# ---------------------------------------------------------------------- vectorized torch Philox4x32


def philox_gumbel_noise(
    seeds: torch.Tensor,  # [...] int64
    positions: torch.Tensor,  # [...] int64
    token_ids: torch.Tensor,  # [..., N] int64
) -> torch.Tensor:
    """Vectorized 10-round Philox4x32 ``Gumbel(0, 1)`` noise ``[..., N]`` fp64/fp32 on CPU or CUDA.

    Computes exact unsigned 32x32->64 products in int64 (safe since ``0xFFFFFFFF * 0xFFFFFFFF < 2^64``,
    split via 16-bit halves when needed to stay strictly non-negative in signed int64!).
    """
    dev = token_ids.device
    s = seeds.to(device=dev, dtype=torch.int64).unsqueeze(-1)
    p = positions.to(device=dev, dtype=torch.int64).unsqueeze(-1)
    ids = token_ids.to(device=dev, dtype=torch.int64)

    mask32 = 0xFFFFFFFF
    c0 = ids & mask32
    c1 = (p & mask32).expand_as(c0).clone()
    c2 = ((p >> 32) & mask32).expand_as(c0).clone()
    c3 = torch.zeros_like(c0)
    k0 = (s & mask32).expand_as(c0).clone()
    k1 = ((s >> 32) & mask32).expand_as(c0).clone()

    m0_hi, m0_lo = PHILOX_M0 >> 16, PHILOX_M0 & 0xFFFF
    m1_hi, m1_lo = PHILOX_M1 >> 16, PHILOX_M1 & 0xFFFF

    def mul32_hi_lo(
        a: torch.Tensor, b_hi: int, b_lo: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Unsigned 32x32 -> (hi32, lo32) using only non-negative signed int64 ops (< 2^62).
        a_hi = (a >> 16) & 0xFFFF
        a_lo = a & 0xFFFF
        ll = a_lo * b_lo
        lh = a_lo * b_hi
        hl = a_hi * b_lo
        hh = a_hi * b_hi
        mid = (ll >> 16) + (lh & 0xFFFF) + (hl & 0xFFFF)
        lo = ((mid & 0xFFFF) << 16) | (ll & 0xFFFF)
        hi = (hh + (lh >> 16) + (hl >> 16) + (mid >> 16)) & mask32
        return hi, lo

    for _ in range(10):
        hi0, lo0 = mul32_hi_lo(c0, m0_hi, m0_lo)
        hi1, lo1 = mul32_hi_lo(c2, m1_hi, m1_lo)
        c0, c1, c2, c3 = (
            (hi1 ^ c1 ^ k0) & mask32,
            lo1,
            (hi0 ^ c3 ^ k1) & mask32,
            lo0,
        )
        k0 = (k0 + PHILOX_W0) & mask32
        k1 = (k1 + PHILOX_W1) & mask32

    # 24-bit open-interval uniform matching _philox_gumbel_u32 bit-for-bit across CPU & sm_89 CUDA.
    u24 = ((c0 >> 8) & 0xFFFFFF).to(torch.float32)
    u = (u24 + 0.5) * (1.0 / 16777216.0)
    return -torch.log(-torch.log(u))


if _HAS_TRITON:

    @triton.jit
    def _philox_gumbel_u32(c0_in, c1_in, c2_in, k0_in, k1_in):
        """10-round Philox4x32 -> float32 Gumbel(0, 1) using pure sm_89 uint32 math."""
        c0 = c0_in.to(tl.uint32)
        c1 = c1_in.to(tl.uint32)
        c2 = c2_in.to(tl.uint32)
        c3 = tl.zeros_like(c0)
        k0 = k0_in.to(tl.uint32)
        k1 = k1_in.to(tl.uint32)
        M0: tl.constexpr = 0xD2511F53
        M1: tl.constexpr = 0xCD9E8D57
        W0: tl.constexpr = 0x9E3779B9
        W1: tl.constexpr = 0xBB67AE85
        for _ in tl.static_range(10):
            p0_lo = c0 * M0
            p0_hi = tl.umulhi(c0, M0)
            p1_lo = c2 * M1
            p1_hi = tl.umulhi(c2, M1)
            nc0 = p1_hi ^ c1 ^ k0
            nc1 = p1_lo
            nc2 = p0_hi ^ c3 ^ k1
            nc3 = p0_lo
            c0, c1, c2, c3 = nc0, nc1, nc2, nc3
            k0 = k0 + W0
            k1 = k1 + W1
        # 24-bit open-interval uniform in (0, 1) -> exact fp32 Gumbel(0, 1).
        u24 = (c0 >> 8).to(tl.float32)
        half = tl.full((), 0.5, dtype=tl.float32)
        inv24 = tl.full((), 1.0 / 16777216.0, dtype=tl.float32)
        u = (u24 + half) * inv24
        return (-tl.log(-tl.log(u))).to(tl.float32)

    @triton.jit
    def _gumbel_argmax_dense_kernel(
        probs_ptr,  # [R, V] fp32
        seeds_ptr,  # [R] int64
        pos_ptr,  # [R] int64
        out_ptr,  # [R] int64
        vocab_size,
        probs_row_stride,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        seed = tl.load(seeds_ptr + row).to(tl.int64)
        pos = tl.load(pos_ptr + row).to(tl.int64)
        k0 = (seed & 0xFFFFFFFF).to(tl.uint32)
        k1 = ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32)
        p_lo = (pos & 0xFFFFFFFF).to(tl.uint32)
        p_hi = ((pos >> 32) & 0xFFFFFFFF).to(tl.uint32)

        neg_inf = tl.full((), float("-inf"), dtype=tl.float32)
        eps_p = tl.full((), 1e-38, dtype=tl.float32)
        best_score = neg_inf
        best_id = tl.full((), 0, dtype=tl.int64)
        offs_base = tl.arange(0, BLOCK_V)
        for v0 in range(0, vocab_size, BLOCK_V):
            vid = v0 + offs_base
            mask = vid < vocab_size
            p = tl.load(
                probs_ptr + row * probs_row_stride + vid, mask=mask, other=0.0
            ).to(tl.float32)
            g = _philox_gumbel_u32(vid.to(tl.uint32), p_lo, p_hi, k0, k1)
            score = tl.where(
                mask & (p > 0.0), tl.log(tl.maximum(p, eps_p)) + g, neg_inf
            ).to(tl.float32)
            blk_max = tl.max(score, axis=0).to(tl.float32)
            # Tie-break to lowest token id.
            blk_id = tl.min(tl.where(score == blk_max, vid, vocab_size), axis=0).to(
                tl.int64
            )
            take = (blk_max > best_score) | (
                (blk_max == best_score) & (blk_id < best_id)
            )
            best_score = tl.where(take, blk_max, best_score).to(tl.float32)
            best_id = tl.where(take, blk_id, best_id).to(tl.int64)
        tl.store(out_ptr + row, best_id)

    @triton.jit
    def _gumbel_argmax_support_kernel(
        probs_ptr,  # [R, K] fp32
        ids_ptr,  # [R, K] int64
        seeds_ptr,  # [R] int64
        pos_ptr,  # [R] int64
        out_ptr,  # [R] int64
        K,
        probs_row_stride,
        ids_row_stride,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        seed = tl.load(seeds_ptr + row).to(tl.int64)
        pos = tl.load(pos_ptr + row).to(tl.int64)
        k0 = (seed & 0xFFFFFFFF).to(tl.uint32)
        k1 = ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32)
        p_lo = (pos & 0xFFFFFFFF).to(tl.uint32)
        p_hi = ((pos >> 32) & 0xFFFFFFFF).to(tl.uint32)

        sentinel_id = tl.full((), 9223372036854775807, dtype=tl.int64)
        neg_inf = tl.full((), float("-inf"), dtype=tl.float32)
        eps_p = tl.full((), 1e-38, dtype=tl.float32)
        best_score = neg_inf
        best_id = sentinel_id
        offs_base = tl.arange(0, BLOCK_K)
        for c0 in range(0, K, BLOCK_K):
            cid = c0 + offs_base
            mask = cid < K
            p = tl.load(
                probs_ptr + row * probs_row_stride + cid, mask=mask, other=0.0
            ).to(tl.float32)
            tid = tl.load(
                ids_ptr + row * ids_row_stride + cid, mask=mask, other=sentinel_id
            ).to(tl.int64)
            g = _philox_gumbel_u32((tid & 0xFFFFFFFF).to(tl.uint32), p_lo, p_hi, k0, k1)
            score = tl.where(
                mask & (p > 0.0), tl.log(tl.maximum(p, eps_p)) + g, neg_inf
            ).to(tl.float32)
            blk_max = tl.max(score, axis=0).to(tl.float32)
            blk_id = tl.min(
                tl.where(mask & (score == blk_max), tid, sentinel_id), axis=0
            ).to(tl.int64)
            take = (blk_max > best_score) | (
                (blk_max == best_score) & (blk_id < best_id)
            )
            best_score = tl.where(take, blk_max, best_score).to(tl.float32)
            best_id = tl.where(take, blk_id, best_id).to(tl.int64)
        out_id = tl.where(
            best_id == sentinel_id, tl.full((), 0, dtype=tl.int64), best_id
        )
        tl.store(out_ptr + row, out_id)


def gumbel_argmax_probs(
    probs: torch.Tensor,  # [R, V] fp32
    seeds: torch.Tensor,  # [R] int64
    positions: torch.Tensor,  # [R] int64
) -> torch.Tensor:
    """Exact Gumbel-Max draw ``argmax_{v: p(v)>0} (ln p(v) + G(seed, pos, v))`` over dense ``probs [R, V]``."""
    rows, vocab = probs.shape
    dev = probs.device
    if probs.is_cuda and _HAS_TRITON:
        out = torch.empty((rows,), dtype=torch.int64, device=dev)
        _gumbel_argmax_dense_kernel[(rows,)](
            probs.contiguous(),
            seeds.to(device=dev, dtype=torch.int64).contiguous(),
            positions.to(device=dev, dtype=torch.int64).contiguous(),
            out,
            vocab,
            probs.stride(0),
            BLOCK_V=1024,
            num_warps=4,
        )
        return out

    vids = (
        torch.arange(vocab, dtype=torch.int64, device=dev).unsqueeze(0).expand(rows, -1)
    )
    g = philox_gumbel_noise(seeds, positions, vids)
    log_p = torch.where(
        probs > 0.0,
        torch.log(probs.clamp_min(1e-38)),
        torch.full_like(probs, float("-inf")),
    )
    scores = log_p + g
    return scores.argmax(dim=-1).to(torch.int64)


def gumbel_argmax_support(
    probs: torch.Tensor,  # [R, K] fp32
    sup_ids: torch.Tensor,  # [R, K] int64
    seeds: torch.Tensor,  # [R] int64
    positions: torch.Tensor,  # [R] int64
) -> torch.Tensor:
    """Exact Gumbel-Max draw over a sparse candidate support ``(probs [R, K], sup_ids [R, K])``.

    Deterministic lowest-token-id tie breaking matches the dense path bit-for-bit whenever
    the target distribution's nonzero mass lies inside ``sup_ids``.
    """
    if probs.is_cuda and sup_ids.is_cuda and _HAS_TRITON:
        rows, k_sup = probs.shape
        dev = probs.device
        out = torch.empty((rows,), dtype=torch.int64, device=dev)
        if rows == 0 or k_sup == 0:
            return out.zero_()
        probs_c = probs.float().contiguous()
        ids_c = sup_ids.to(device=dev, dtype=torch.int64).contiguous()
        block_k = min(max(16, triton.next_power_of_2(k_sup)), 1024)
        warps = 1 if block_k <= 64 else (2 if block_k <= 256 else 4)
        _gumbel_argmax_support_kernel[(rows,)](
            probs_c,
            ids_c,
            seeds.to(device=dev, dtype=torch.int64).contiguous(),
            positions.to(device=dev, dtype=torch.int64).contiguous(),
            out,
            k_sup,
            probs_c.stride(0),
            ids_c.stride(0),
            BLOCK_K=block_k,
            num_warps=warps,
        )
        return out

    g = philox_gumbel_noise(seeds, positions, sup_ids)
    log_p = torch.where(
        probs > 0.0,
        torch.log(probs.clamp_min(1e-38)),
        torch.full_like(probs, float("-inf")),
    )
    scores = log_p + g
    # Deterministic tie-break to lowest token id: sort by token id asc first, then argmax takes first tie.
    order = torch.argsort(sup_ids, dim=-1, stable=True)
    sorted_ids = sup_ids.gather(1, order)
    sorted_scores = scores.gather(1, order)
    best_idx = sorted_scores.argmax(dim=-1, keepdim=True)
    return sorted_ids.gather(1, best_idx).squeeze(1).to(torch.int64)


def gumbel_select_candidates(
    candidate_ids: torch.Tensor,  # [bs, k, K] int64
    scores: torch.Tensor,  # [bs, k, K] fp32
    temperature: torch.Tensor,  # [bs] fp32
    greedy: torch.Tensor,  # [bs] bool
    seeds: torch.Tensor,  # [bs] int64
    starts: torch.Tensor,  # [bs] int64
) -> tuple[torch.Tensor, torch.Tensor]:
    """Coupled Philox Gumbel-Max path draw over DFlash2 candidate scores.

    Returns ``(tokens [bs, k] int64, probs [bs, k, K] fp32)``.
    """
    bs, slots, top_k = candidate_ids.shape
    dev = candidate_ids.device
    scaled = scores.float() / temperature.float().clamp_min(1e-6).view(bs, 1, 1)
    probs = torch.softmax(scaled, dim=-1)
    pos = starts.to(device=dev, dtype=torch.int64).unsqueeze(1) + torch.arange(
        slots, device=dev, dtype=torch.int64
    ).unsqueeze(0)
    seeds_2d = seeds.to(device=dev, dtype=torch.int64).unsqueeze(1).expand(bs, slots)
    sampled = gumbel_argmax_support(
        probs.reshape(bs * slots, top_k),
        candidate_ids.reshape(bs * slots, top_k),
        seeds_2d.reshape(-1),
        pos.reshape(-1),
    ).view(bs, slots)

    # Greedy rows pick argmax with lowest-id tie break.
    best_idx = scores.argmax(dim=-1, keepdim=True)
    greedy_toks = candidate_ids.gather(-1, best_idx).squeeze(-1)
    greedy_mask = greedy.view(bs, 1)
    tokens = torch.where(greedy_mask, greedy_toks, sampled)
    one_hot = torch.zeros_like(probs).scatter_(-1, best_idx, 1.0)
    q = torch.where(greedy_mask.unsqueeze(-1), one_hot, probs)
    return tokens.to(torch.int64), q


def gumbel_reject(
    logits: torch.Tensor,  # [bs*(k+1), V]
    drafts: torch.Tensor,  # [bs, k] int64
    args: BatchSamplingArgs,
    sampler: Sampler,
    seeds: torch.Tensor,  # [bs] int64
    starts: torch.Tensor,  # [bs] int64
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact coupled Gumbel-Max verification on full-vocab target logits (``KL = 0.0``).

    Preserves greedy rows (argmax) and explicitly seeded rows (``args.seeded_rows`` inverse-CDF).
    """
    from freetoken.spec.rejection import reject

    if args.temperatures is None or args.all_non_greedy_seeded:
        return reject(logits, drafts, args, sampler)

    bs, k = drafts.shape
    width = k + 1
    dev = logits.device
    prepared = sampler._prepare_verify_logits(logits, args, drafts)
    probs = sampler._probs_from_prepared(prepared, args, width)

    pos = (
        starts.to(device=dev, dtype=torch.int64).unsqueeze(1)
        + torch.arange(width, device=dev, dtype=torch.int64).unsqueeze(0)
    ).reshape(-1)
    seeds_flat = (
        seeds.to(device=dev, dtype=torch.int64)
        .unsqueeze(1)
        .expand(bs, width)
        .reshape(-1)
    )
    sampled = gumbel_argmax_probs(probs, seeds_flat, pos)
    if args.greedy_mask is not None:
        greedy_toks = torch.argmax(prepared, dim=-1).to(sampled.dtype)
        sampled = torch.where(
            args.greedy_mask.repeat_interleave(width), greedy_toks, sampled
        )
    out = sampled.view(bs, width).to(torch.int64)
    emitted = (drafts == out[:, :k]).to(torch.int64).cumprod(dim=1).sum(dim=1)

    if args.seeded_rows:
        s_idx, y = sampler.sample_seeded_verify_subset(prepared, args, width)
        em_s = (
            (drafts.index_select(0, s_idx) == y[:, :k])
            .to(torch.int64)
            .cumprod(dim=1)
            .sum(dim=1)
        )
        out.index_copy_(0, s_idx, y)
        emitted.index_copy_(0, s_idx, em_s)

    return out, emitted


def sparse_gumbel_reject(
    sup_vals: torch.Tensor,  # [bs*(k+1), K] fp32
    sup_ids: torch.Tensor,  # [bs*(k+1), K] int64
    drafts: torch.Tensor,  # [bs, k] int64
    args: BatchSamplingArgs,
    seeds: torch.Tensor,  # [bs] int64
    starts: torch.Tensor,  # [bs] int64
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact coupled Gumbel-Max verification on the sparse top-K target support (``KL = 0.0``)."""
    from freetoken.spec.sparse_verify import (
        _sample_seeded_support_subset,
        sparse_reject,
        sparse_support_probs,
    )

    if args.temperatures is None or args.all_non_greedy_seeded:
        return sparse_reject(sup_vals, sup_ids, drafts, args)

    bs, k = drafts.shape
    width = k + 1
    dev = sup_vals.device
    probs = sparse_support_probs(sup_vals, args, width)

    pos = (
        starts.to(device=dev, dtype=torch.int64).unsqueeze(1)
        + torch.arange(width, device=dev, dtype=torch.int64).unsqueeze(0)
    ).reshape(-1)
    seeds_flat = (
        seeds.to(device=dev, dtype=torch.int64)
        .unsqueeze(1)
        .expand(bs, width)
        .reshape(-1)
    )
    sampled = gumbel_argmax_support(probs, sup_ids, seeds_flat, pos)
    if args.greedy_mask is not None:
        greedy_toks = sup_ids[:, 0].to(sampled.dtype)
        sampled = torch.where(
            args.greedy_mask.repeat_interleave(width), greedy_toks, sampled
        )
    out = sampled.view(bs, width).to(torch.int64)
    emitted = (drafts == out[:, :k]).to(torch.int64).cumprod(dim=1).sum(dim=1)

    if args.seeded_rows:
        s_idx, y = _sample_seeded_support_subset(probs, sup_ids, args, width)
        em_s = (
            (drafts.index_select(0, s_idx) == y[:, :k])
            .to(torch.int64)
            .cumprod(dim=1)
            .sum(dim=1)
        )
        out.index_copy_(0, s_idx, y)
        emitted.index_copy_(0, s_idx, em_s)

    return out, emitted
