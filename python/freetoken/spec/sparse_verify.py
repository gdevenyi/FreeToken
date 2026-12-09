"""TP>1 sparse top-K all-gather for exact speculative verification (``FREETOKEN_DFLASH_SPARSE_VERIFY``).

Instead of all-gathering full ``[rows, V]`` BF16 target logits (20-24 MiB over PCIe on TP=2) and
transposing them every verify step, each TP rank packs only its local vocab shard's top-``W``
``(float32_bits, global_token_id)`` shortlist (~10 KiB for ``top_k <= 64``, or ~320 B for greedy
``top_k = 1``), all-gathers the compact int32 shortlists, merges them with exact lowest-id tie
breaking, and runs exact target verification on the merged support.

Whenever full-vocab logits are required (grammar/structured outputs, logprobs, penalties,
logit processors, or unbounded/large ``top_k > 64``), the caller falls back cleanly to
``ParallelLMHead.gather_local_logits`` so ``KL = 0.0`` always holds.

Reference: sglang ``srt/speculative/dflash_sparse_verify.py`` &
``kernels/ops/speculative/dflash_sparse_verify.py`` (commit ``6a7eb7f2b6``).
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

from freetoken.env import ENV

if TYPE_CHECKING:
    from freetoken.core import Batch
    from freetoken.engine.sample import BatchSamplingArgs, Sampler
    from freetoken.layers.embedding import ParallelLMHead

# Support cap: bounded merge width `tp_size * next_pow2(max_top_k + 16)` fits cleanly in registers.
SPARSE_VERIFY_MAX_TOP_K = 64

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # noqa: BLE001
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


def sparse_verify_enabled() -> bool:
    """Whether ``FREETOKEN_DFLASH_SPARSE_VERIFY`` is active (default True)."""
    raw = os.getenv("FREETOKEN_DFLASH_SPARSE_VERIFY")
    if raw is not None and raw.strip():
        return raw.strip().lower() in ("1", "true", "yes", "on")
    return bool(ENV.DFLASH_SPARSE_VERIFY.value)


def _next_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def shard_topk_width(max_top_k: int) -> int:
    """Per-shard shortlist width ``W``.

    - Greedy (``max_top_k == 1``): ``W = 1`` (exact global argmax, 8 B/row).
    - Sampled (``max_top_k >= 2``): ``next_pow2(max_top_k + 16)`` so bf16 ties at the
      k-th boundary across TP shards resolve deterministically to the lowest token id.
    """
    if max_top_k <= 1:
        return 1
    return _next_power_of_2(max_top_k + 16)


def sparse_verify_eligibility(
    batch: Batch,
    sample_args: BatchSamplingArgs,
    head: ParallelLMHead | None,
    *,
    max_cap: int = SPARSE_VERIFY_MAX_TOP_K,
) -> tuple[bool, int]:
    """TP-symmetric predicate returning ``(eligible, eff_max_top_k)``.

    Reads ONLY TP-identical fields (``req.sampling_params`` and ``head`` geometry), NEVER
    rank-0-only grammar matcher state, so every TP rank takes the exact same collective path.
    """
    if head is None or head.tp_size <= 1 or not batch.reqs:
        return False, 0

    params = [r.sampling_params for r in batch.reqs]
    for sp in params:
        if sp is None:
            return False, 0
        if (
            sp.logprobs
            or sp.structured_output is not None
            or sp.needs_logits_processing
            or sp.presence_penalty != 0.0
            or sp.frequency_penalty != 0.0
            or sp.repetition_penalty != 1.0
        ):
            return False, 0

    # Also double-check sample_args for non-SP-derived logprobs (e.g. direct unit-test calls).
    if (
        sample_args.logprob_all_rows
        or sample_args.logprob_row_idx is not None
        or sample_args.penalties
        or sample_args.repetitions
    ):
        return False, 0

    if all(sp.is_greedy for sp in params):
        return True, 1

    eff_k = 1
    for sp in params:
        if sp.is_greedy:
            continue
        tk = int(sp.top_k)
        if tk < 1 or tk > max_cap:
            return False, 0
        if tk > eff_k:
            eff_k = tk

    if eff_k > head.num_embeddings:
        eff_k = head.num_embeddings
    return True, eff_k


if _HAS_TRITON:

    @triton.jit
    def _pack_shard_topk_kernel(
        vals_ptr,
        ids_ptr,
        out_ptr,
        vals_row_stride,
        ids_row_stride,
        col_offset,
        valid_w,
        W: tl.constexpr,
    ):
        # out[row] = [float32 bits of W values | W global ids], int32.
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, W)
        ok = offs < valid_w
        v = tl.load(
            vals_ptr + row * vals_row_stride + offs, mask=ok, other=float("-inf")
        ).to(tl.float32)
        i = tl.load(ids_ptr + row * ids_row_stride + offs, mask=ok, other=0).to(
            tl.int32
        )
        gid = tl.where(ok, i + col_offset, 0x7FFFFFFF)
        base = out_ptr + row * (2 * W)
        tl.store(base + offs, v.to(tl.int32, bitcast=True))
        tl.store(base + W + offs, gid)

    @triton.jit
    def _merge_support_kernel(
        gathered_ptr,  # [world * rows, 2 * W] int32 (rank-major)
        sup_vals_ptr,  # [rows, K_OUT] fp32 sorted desc
        sup_ids_ptr,  # [rows, K_OUT] int64
        num_rows,
        k_out,
        W: tl.constexpr,
        WORLD: tl.constexpr,
        N_BLOCK: tl.constexpr,  # next_pow2(WORLD * W)
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, N_BLOCK)
        valid = offs < WORLD * W
        r = (offs // W).to(tl.int64)
        c = (offs % W).to(tl.int64)
        base = gathered_ptr + (r * num_rows + row) * (2 * W)
        bits = tl.load(base + c, mask=valid, other=0)
        ids = tl.load(base + W + c, mask=valid, other=0x7FFFFFFF)
        x = bits.to(tl.float32, bitcast=True)
        # NaN or padding sorts below every finite logit.
        is_ok = valid & (x == x) & (ids < 0x7FFFFFFF)
        x = tl.where(is_ok, x, float("-inf"))
        ids = tl.where(is_ok, ids, 0x7FFFFFFF)
        xb = x.to(tl.int32, bitcast=True)
        ordered = tl.where(xb >= 0, xb, xb ^ 0x7FFFFFFF)
        # Order-preserving int64 key: high 32 bits = ordered float (desc),
        # low 32 bits = 0x7FFFFFFF - id (desc => id asc on ties).
        key = (ordered.to(tl.int64) << 32) | (0x7FFFFFFF - ids).to(tl.int64)
        key = tl.sort(key, descending=True)
        out_ids = (0x7FFFFFFF - (key & 0xFFFFFFFF)).to(tl.int64)
        hi = (key >> 32).to(tl.int32)
        out_bits = tl.where(hi >= 0, hi, hi ^ 0x7FFFFFFF)
        out_vals = out_bits.to(tl.float32, bitcast=True)
        keep = offs < k_out
        tl.store(sup_vals_ptr + row * k_out + offs, out_vals, mask=keep)
        tl.store(sup_ids_ptr + row * k_out + offs, out_ids, mask=keep)


def _float32_to_ordered_i32(x: torch.Tensor) -> torch.Tensor:
    bits = x.contiguous().view(torch.int32)
    return torch.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)


def _ordered_i32_to_float32(ordered: torch.Tensor) -> torch.Tensor:
    bits = torch.where(ordered >= 0, ordered, ordered ^ 0x7FFFFFFF)
    return bits.contiguous().view(torch.float32)


def pack_shard_topk(
    logits_shard: torch.Tensor,
    *,
    max_top_k: int,
    vocab_start: int,
    vocab_count: int,
) -> torch.Tensor:
    """Pack this rank's top-``W`` ``(float32_bits, global_id)`` into ``[rows, 2 * W]`` int32."""
    valid = logits_shard[:, :vocab_count].float().contiguous()
    rows = valid.shape[0]
    w = shard_topk_width(max_top_k)

    if w == 1:
        vals, ids = valid.max(dim=-1)
        out = torch.empty((rows, 2), dtype=torch.int32, device=valid.device)
        out[:, 0] = vals.contiguous().view(torch.int32)
        out[:, 1] = (ids + vocab_start).to(torch.int32)
        return out

    k_local = min(w, vocab_count)
    vals, ids = torch.topk(valid, k=k_local, dim=-1, largest=True, sorted=False)

    if valid.is_cuda and _HAS_TRITON:
        out = torch.empty((rows, 2 * w), dtype=torch.int32, device=valid.device)
        _pack_shard_topk_kernel[(rows,)](
            vals,
            ids,
            out,
            vals.stride(0),
            ids.stride(0),
            vocab_start,
            k_local,
            W=w,
        )
        return out

    out = torch.empty((rows, 2 * w), dtype=torch.int32, device=valid.device)
    vals_f32 = vals.float().contiguous()
    ids_i32 = (ids + vocab_start).to(torch.int32)
    if k_local < w:
        pad = w - k_local
        vals_f32 = torch.nn.functional.pad(vals_f32, (0, pad), value=float("-inf"))
        ids_i32 = torch.nn.functional.pad(ids_i32, (0, pad), value=0x7FFFFFFF)
    out[:, :w] = vals_f32.view(torch.int32)
    out[:, w:] = ids_i32
    return out


def merge_shard_topk(
    gathered: torch.Tensor, *, world: int, max_top_k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge rank-major all-gathered ``[world * rows, 2 * W]`` int32 shortlists into exact global top-``max_top_k``.

    Returns ``(sup_vals [rows, max_top_k] fp32 desc, sup_ids [rows, max_top_k] int64)`` with
    deterministic lowest-id tie breaking.
    """
    rows = gathered.shape[0] // world
    w = gathered.shape[1] // 2
    k_out = max(1, int(max_top_k))

    if gathered.is_cuda and _HAS_TRITON and w > 1:
        n_block = max(16, _next_power_of_2(world * w))
        sup_vals = torch.empty(
            (rows, k_out), dtype=torch.float32, device=gathered.device
        )
        sup_ids = torch.empty((rows, k_out), dtype=torch.int64, device=gathered.device)
        _merge_support_kernel[(rows,)](
            gathered.contiguous(),
            sup_vals,
            sup_ids,
            rows,
            k_out,
            W=w,
            WORLD=world,
            N_BLOCK=n_block,
        )
        return sup_vals, sup_ids

    # Rank-major [world, rows, 2*W] -> [rows, world * W]
    view = gathered.contiguous().view(world, rows, 2, w)
    bits = view[:, :, 0, :].permute(1, 0, 2).reshape(rows, world * w).contiguous()
    ids = view[:, :, 1, :].permute(1, 0, 2).reshape(rows, world * w).contiguous()
    vals = bits.view(torch.float32)
    is_ok = (~torch.isnan(vals)) & (ids < 0x7FFFFFFF)
    vals = torch.where(is_ok, vals, torch.full_like(vals, float("-inf")))
    ids = torch.where(is_ok, ids, torch.full_like(ids, 0x7FFFFFFF))

    ordered = _float32_to_ordered_i32(vals).to(torch.int64)
    key = (ordered << 32) | (0x7FFFFFFF - ids.to(torch.int64))
    top_keys, _ = torch.topk(
        key, k=min(k_out, world * w), dim=-1, largest=True, sorted=True
    )
    out_ids = 0x7FFFFFFF - (top_keys & 0xFFFFFFFF)
    out_vals = _ordered_i32_to_float32((top_keys >> 32).to(torch.int32))
    if top_keys.shape[1] < k_out:
        pad = k_out - top_keys.shape[1]
        out_vals = torch.nn.functional.pad(out_vals, (0, pad), value=float("-inf"))
        out_ids = torch.nn.functional.pad(out_ids, (0, pad), value=0)
    return out_vals.contiguous(), out_ids.to(torch.int64).contiguous()


def gather_sparse_verify_support(
    logits_shard: torch.Tensor,
    head: ParallelLMHead,
    max_top_k: int,
    comm=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack local shard top-k, all-gather across TP ranks, and merge into exact global top-k support."""
    start, count = head.vocab_range
    packed = pack_shard_topk(
        logits_shard,
        max_top_k=max_top_k,
        vocab_start=start,
        vocab_count=count,
    )
    group = head._group if comm is None else comm
    gathered = group.all_gather(packed)
    return merge_shard_topk(gathered, world=head.tp_size, max_top_k=max_top_k)


def sparse_support_probs(
    sup_vals: torch.Tensor,
    args: BatchSamplingArgs,
    width: int,
) -> torch.Tensor:
    """Exact target probabilities ``[bs * width, K]`` over the sorted top-K support.

    Applies per-request temperature, per-request ``top_k``, per-request ``top_p``, and
    greedy one-hot masking. Because ``top_k`` zeroes everything outside the support, the
    full-vocabulary softmax partition function cancels identically (``KL = 0.0``).
    """
    assert args.temperatures is not None
    n_rows, k_sup = sup_vals.shape
    dev = sup_vals.device
    temps = args.temperatures.repeat_interleave(width).float().clamp_min(1e-6)
    z = sup_vals.float() / temps.unsqueeze(1)

    if args.top_k is not None:
        tk = args.top_k.repeat_interleave(width).to(torch.int64).clamp(1, k_sup)
        cols = torch.arange(k_sup, device=dev).unsqueeze(0)
        z = torch.where(cols < tk.unsqueeze(1), z, torch.full_like(z, float("-inf")))

    probs = torch.softmax(z, dim=-1)

    if args.top_p is not None:
        tp = args.top_p.repeat_interleave(width).float().clamp(1e-6, 1.0)
        # sup_vals is sorted descending, so probs is already sorted descending along dim=-1.
        cum = probs.cumsum(dim=-1)
        keep = (cum - probs) < tp.unsqueeze(1)
        keep[:, 0] = True
        probs = torch.where(keep, probs, torch.zeros_like(probs))
        denom = probs.sum(dim=-1, keepdim=True).clamp_min(1e-30)
        probs = probs / denom

    if args.greedy_mask is not None:
        greedy = args.greedy_mask.repeat_interleave(width).unsqueeze(1)
        one_hot = torch.zeros_like(probs)
        one_hot[:, 0] = 1.0
        probs = torch.where(greedy, one_hot, probs)

    return probs


def _sample_from_support(
    probs: torch.Tensor,
    sup_ids: torch.Tensor,
    *,
    uniforms: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample one token id per row from ``probs [R, K]`` over ``sup_ids [R, K]``.

    When ``uniforms`` is provided, scans the support in ascending token-id order to match
    full-vocab inverse-CDF sampling bit-for-bit.
    """
    if uniforms is not None:
        order = torch.argsort(sup_ids, dim=-1, stable=True)
        sorted_ids = sup_ids.gather(1, order)
        sorted_p = probs.gather(1, order)
        cdf = sorted_p.cumsum(dim=-1)
        cdf[:, -1] = 1.0
        u = uniforms.to(device=probs.device, dtype=torch.float32).unsqueeze(1)
        idx = (u >= cdf).sum(dim=-1).clamp(max=sup_ids.shape[1] - 1)
        # Guard fp32 cdf rounding onto a zero-prob trailing slot.
        cols = torch.arange(sup_ids.shape[1], device=probs.device).unsqueeze(0)
        valid = (cols <= idx.unsqueeze(1)) & (sorted_p > 0)
        safe_idx = torch.where(valid, cols, torch.zeros_like(cols)).amax(dim=-1)
        return sorted_ids.gather(1, safe_idx.unsqueeze(1)).squeeze(1)

    u = torch.rand((probs.shape[0], 1), device=probs.device, dtype=torch.float32)
    cdf = probs.cumsum(dim=-1)
    cdf[:, -1] = 1.0
    idx = (u >= cdf).sum(dim=-1).clamp(max=probs.shape[1] - 1)
    cols = torch.arange(probs.shape[1], device=probs.device).unsqueeze(0)
    valid = (cols <= idx.unsqueeze(1)) & (probs > 0)
    safe_idx = torch.where(valid, cols, torch.zeros_like(cols)).amax(dim=-1)
    return sup_ids.gather(1, safe_idx.unsqueeze(1)).squeeze(1)


def _sample_seeded_support_subset(
    probs_2d: torch.Tensor,
    sup_ids_2d: torch.Tensor,
    args: BatchSamplingArgs,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic inverse-CDF sample for ``args.seeded_rows`` over the sparse support."""
    from freetoken.engine.sample import make_device_tensor, step_uniform

    dev = probs_2d.device
    req_rows = [r for r, _, _, _, _, _ in args.seeded_rows]
    row_idx = make_device_tensor(req_rows, torch.int64, dev)
    offsets = torch.arange(width, device=dev)
    flat_idx = (row_idx.unsqueeze(1) * width + offsets).flatten()
    u_vals = [
        step_uniform(seed, gen_len + j)
        for _, seed, gen_len, _, _, _ in args.seeded_rows
        for j in range(width)
    ]
    uniforms = make_device_tensor(u_vals, torch.float32, dev)
    toks = _sample_from_support(
        probs_2d.index_select(0, flat_idx),
        sup_ids_2d.index_select(0, flat_idx),
        uniforms=uniforms,
    ).to(torch.int64)
    return row_idx, toks.view(len(req_rows), width)


def sparse_reject(
    sup_vals: torch.Tensor,
    sup_ids: torch.Tensor,
    drafts: torch.Tensor,
    args: BatchSamplingArgs,
    sampler: Sampler | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact one-hot speculative verify over the sparse top-K support ``(sup_vals, sup_ids)``."""
    from freetoken.kernel.triton.dflash import (
        dflash_accept_and_pack,
        dflash_fused_commit_enabled,
    )

    del sampler
    bs, k = drafts.shape
    width = k + 1
    if args.temperatures is None:
        target = sup_ids[:, 0].view(bs, width).to(torch.int64)
        if dflash_fused_commit_enabled():
            out, emitted, _ = dflash_accept_and_pack(target, drafts)
            return out, emitted
        emitted = (drafts == target[:, :k]).to(torch.int64).cumprod(dim=1).sum(dim=1)
        return target, emitted

    probs = sparse_support_probs(sup_vals, args, width)
    if args.seeded_rows:
        from freetoken.engine.sample import _batch_uniforms

        uniforms = _batch_uniforms(
            bs * width,
            args.seeded_rows,
            width=width,
            all_seeded=args.all_non_greedy_seeded,
            device=probs.device,
        )
        sampled = _sample_from_support(probs, sup_ids, uniforms=uniforms)
    else:
        sampled = _sample_from_support(probs, sup_ids)
    if args.greedy_mask is not None:
        greedy_toks = sup_ids[:, 0].to(sampled.dtype)
        sampled = torch.where(
            args.greedy_mask.repeat_interleave(width), greedy_toks, sampled
        )
    target = sampled.view(bs, width).to(torch.int64)
    if dflash_fused_commit_enabled():
        out, emitted, _ = dflash_accept_and_pack(target, drafts)
        return out, emitted
    emitted = (drafts == target[:, :k]).to(torch.int64).cumprod(dim=1).sum(dim=1)
    return target, emitted


def sparse_reject_with_draft_probs(
    sup_vals: torch.Tensor,
    sup_ids: torch.Tensor,
    drafts: torch.Tensor,
    support_q: torch.Tensor,
    q: torch.Tensor,
    args: BatchSamplingArgs,
    sampler: Sampler | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Leviathan rejection sampling on the sparse top-K target support (``KL = 0.0``).

    Matches ``freetoken.spec.rejection.reject_with_draft_probs`` mathematically:
    every token outside ``sup_ids`` has ``p(v) = 0``, so both ``p(d)`` and the positive
    residual ``max(0, p - q)`` live strictly on ``sup_ids``.
    """
    if args.temperatures is None or args.all_non_greedy_seeded or drafts.shape[1] == 0:
        return sparse_reject(sup_vals, sup_ids, drafts, args, sampler)

    bs, k = drafts.shape
    width = k + 1
    k_sup = sup_vals.shape[-1]
    dev = sup_vals.device

    probs_2d = sparse_support_probs(sup_vals, args, width)
    p = probs_2d.view(bs, width, k_sup)
    sids = sup_ids.view(bs, width, k_sup)

    ok = torch.isfinite(q).flatten(1).all(dim=1) & (
        (q.sum(dim=-1) - 1.0).abs() < 1e-3
    ).all(dim=1)
    if args.greedy_mask is not None:
        ok = ok & (~args.greedy_mask)
    q_clean = torch.where(
        ok.view(-1, 1, 1), q.float(), torch.zeros_like(q, dtype=torch.float32)
    )

    d = drafts.unsqueeze(-1)  # [bs, k, 1]
    p_d = (p[:, :k] * (sids[:, :k] == d)).sum(dim=-1)
    q_d = torch.where(ok.view(-1, 1), (q_clean * (support_q == d)).sum(dim=-1), 1.0)
    accept = torch.rand_like(p_d) * q_d < p_d
    emitted = accept.to(torch.int64).cumprod(dim=1).sum(dim=1)

    rows = torch.arange(bs, device=dev)
    slot = emitted.clamp(max=k - 1)
    rejected = (emitted < k).view(-1, 1)

    pick = p[rows, emitted].clone()  # [bs, K]
    row_sids = sids[rows, emitted]  # [bs, K]
    # Project q[rows, slot] onto row_sids: match [bs, K, KS]
    q_ids_slot = support_q[rows, slot]  # [bs, KS]
    q_vals_slot = q_clean[rows, slot]  # [bs, KS]
    q_on_sup = (
        (row_sids.unsqueeze(-1) == q_ids_slot.unsqueeze(1)).float()
        * q_vals_slot.unsqueeze(1)
    ).sum(dim=-1)
    pick = pick - q_on_sup * rejected.float()
    # Unusable-q / greedy rejected rows use one-hot q at draft token drafts[rows, slot].
    onehot_mask = (rejected & (~ok.view(-1, 1))).float()
    draft_match = (row_sids == drafts[rows, slot].unsqueeze(-1)).float()
    pick = pick - draft_match * onehot_mask
    pick.clamp_(min=0.0)

    total = pick.sum(dim=-1, keepdim=True)
    pick = torch.where(total > 0, pick / total.clamp_min(1e-30), p[rows, emitted])
    recovered = _sample_from_support(pick, row_sids).to(torch.int64)

    from freetoken.kernel.triton.dflash import (
        dflash_commit_block,
        dflash_fused_commit_enabled,
    )

    if dflash_fused_commit_enabled():
        out, _ = dflash_commit_block(drafts, emitted, recovered)
    else:
        out = torch.cat([drafts, drafts[:, -1:]], dim=1)
        out.scatter_(1, emitted.view(-1, 1), recovered.view(-1, 1))

    if args.seeded_rows:
        s_idx, y = _sample_seeded_support_subset(probs_2d, sup_ids, args, width)
        em_s = (
            (drafts.index_select(0, s_idx) == y[:, :k])
            .to(torch.int64)
            .cumprod(dim=1)
            .sum(dim=1)
        )
        out.index_copy_(0, s_idx, y)
        emitted.index_copy_(0, s_idx, em_s)

    return out, emitted
