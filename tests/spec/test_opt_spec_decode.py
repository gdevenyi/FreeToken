"""Unit tests for speculative-decoding and draft-head optimizations on branch ``opt/spec-decode``."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from freetoken.core import Batch, Req, SamplingParams, StructuredOutputSpec
from freetoken.distributed import ParallelGroup
from freetoken.engine.sample import BatchSamplingArgs, Sampler


class _SimTPImpl:
    """Two-rank in-process simulated collective for CPU unit tests."""

    def __init__(
        self, rank: int, peer_tensors: dict[str, list[torch.Tensor | None]]
    ) -> None:
        self.rank = rank
        self.peers = peer_tensors
        self.all_gather_bytes: list[int] = []

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        self.all_gather_bytes.append(x.nbytes)
        slot = self.peers["gather"]
        slot[self.rank] = x.clone()
        assert slot[0] is not None and slot[1] is not None
        return torch.cat([slot[0], slot[1]], dim=0)

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        slot = self.peers["reduce"]
        slot[self.rank] = x.clone()
        assert slot[0] is not None and slot[1] is not None
        return slot[0] + slot[1]


def _make_req(uid: int, sp: SamplingParams, input_ids: list[int] | None = None) -> Req:
    ids = torch.tensor(input_ids or [1, 2, 3, 4], dtype=torch.int32)
    return Req(
        input_ids=ids,
        table_idx=uid,
        cached_len=len(ids) - 1,
        output_len=16,
        uid=uid,
        sampling_params=sp,
        cache_handle=None,  # type: ignore[arg-type]
        prompt_len=len(ids),
    )


# ==============================================================================
# P0 #1: TP=2 Sparse Top-K All-Gather for DFlash2 Verify
# ==============================================================================


def test_sparse_verify_greedy_and_ties_exact_tp2():
    """TP=2 sparse verify top-1 matches full-vocab argmax bit-for-bit including cross-rank ties and odd vocab."""
    from freetoken.layers.embedding import ParallelLMHead
    from freetoken.spec.sparse_verify import (
        gather_sparse_verify_support,
        merge_shard_topk,
        pack_shard_topk,
        sparse_reject,
    )

    torch.manual_seed(11)
    vocab, hidden, rows = (
        131,
        16,
        12,
    )  # odd vocab -> shard 0 has 66, shard 1 has 65 (+1 pad)
    full_w = torch.randn(vocab, hidden)
    x = torch.randn(rows, hidden)
    full_logits = x @ full_w.T
    # Force an exact tie across rank 0 (id=7) and rank 1 (id=70): lowest id (7) must win.
    full_logits[3, :] = -5.0
    full_logits[3, 7] = 9.25
    full_logits[3, 70] = 9.25
    # Force a winner strictly on rank 1 near the end of vocab.
    full_logits[5, :] = -5.0
    full_logits[5, vocab - 1] = 12.5

    h0 = ParallelLMHead(vocab, hidden, tp_size=2, tp_rank=0)
    h1 = ParallelLMHead(vocab, hidden, tp_size=2, tp_rank=1)
    s0, c0 = h0.vocab_range
    s1, c1 = h1.vocab_range
    assert (s0, c0) == (0, 66) and (s1, c1) == (66, 65)

    # Pad shard 1 with a huge value past count to verify out-of-vocab columns are ignored.
    shard0 = full_logits[:, s0 : s0 + c0]
    shard1 = torch.cat(
        [full_logits[:, s1 : s1 + c1], torch.full((rows, 1), 999.0)], dim=1
    )

    p0 = pack_shard_topk(shard0, max_top_k=1, vocab_start=s0, vocab_count=c0)
    p1 = pack_shard_topk(shard1, max_top_k=1, vocab_start=s1, vocab_count=c1)
    assert p0.shape == (rows, 2) and p0.dtype == torch.int32
    gathered = torch.cat([p0, p1], dim=0)
    sup_vals, sup_ids = merge_shard_topk(gathered, world=2, max_top_k=1)

    want_ids = full_logits.argmax(dim=-1)
    assert torch.equal(sup_ids[:, 0], want_ids)
    assert int(sup_ids[3, 0]) == 7
    assert int(sup_ids[5, 0]) == vocab - 1
    torch.testing.assert_close(
        sup_vals[:, 0], full_logits.gather(1, want_ids.unsqueeze(1)).squeeze(1)
    )

    # Also verify sparse_reject matches dense reject on greedy batches.
    bs, k = 3, 3
    drafts = want_ids.view(bs, k + 1)[:, :k].clone()
    drafts[1, 1] = (drafts[1, 1] + 1) % vocab  # force mismatch at slot 1
    drafts[2, 0] = (drafts[2, 0] + 1) % vocab  # force mismatch at slot 0
    args = BatchSamplingArgs(temperatures=None)
    out, emitted = sparse_reject(sup_vals, sup_ids, drafts, args)
    assert emitted.tolist() == [3, 1, 0]
    assert torch.equal(out, want_ids.view(bs, k + 1))

    # Verify ParallelLMHead.gather_local_logits matches full_logits cleanly.
    peers: dict[str, list[torch.Tensor | None]] = {
        "gather": [None, None],
        "reduce": [None, None],
    }
    impl0, impl1 = _SimTPImpl(0, peers), _SimTPImpl(1, peers)
    h0._group = ParallelGroup(0, 2, impl=impl0)
    h1._group = ParallelGroup(1, 2, impl=impl1)
    # Pre-populate rank 1's gather slot for single-threaded simulation of rank 0.
    peers["gather"][1] = pack_shard_topk(
        shard1, max_top_k=1, vocab_start=s1, vocab_count=c1
    )
    sv0, si0 = gather_sparse_verify_support(shard0, h0, max_top_k=1)
    assert torch.equal(si0[:, 0], want_ids)
    # Sparse gather moved 8 B/row (96 B) vs full fp32 shard (rows * 66 * 4 = 3168 B).
    assert impl0.all_gather_bytes[-1] == rows * 8


def test_sparse_verify_sampled_topk_topp_and_seeded_kl_zero():
    """Sampled top_k<=64 (+ top_p < 1.0, mixed greedy, and seeded rows) gives exact KL=0.0 probs and seeded parity."""
    from freetoken.spec.rejection import reject
    from freetoken.spec.sparse_verify import (
        merge_shard_topk,
        pack_shard_topk,
        sparse_reject,
        sparse_reject_with_draft_probs,
        sparse_support_probs,
    )

    torch.manual_seed(23)
    vocab, bs, k = 256, 4, 3
    width = k + 1
    rows = bs * width
    full_logits = torch.randn(rows, vocab) * 2.0
    s0, c0 = 0, 128
    s1, c1 = 128, 128

    max_top_k = 20
    p0 = pack_shard_topk(
        full_logits[:, s0 : s0 + c0],
        max_top_k=max_top_k,
        vocab_start=s0,
        vocab_count=c0,
    )
    p1 = pack_shard_topk(
        full_logits[:, s1 : s1 + c1],
        max_top_k=max_top_k,
        vocab_start=s1,
        vocab_count=c1,
    )
    sup_vals, sup_ids = merge_shard_topk(
        torch.cat([p0, p1], dim=0), world=2, max_top_k=max_top_k
    )

    # Mixed batch: req0 greedy, req1 top_k=20 top_p=1.0, req2 top_k=12 top_p=0.85, req3 seeded top_k=16 top_p=0.9
    args = BatchSamplingArgs(
        temperatures=torch.tensor([1.0, 0.7, 1.2, 0.8]),
        top_k=torch.tensor([vocab, 20, 12, 16], dtype=torch.int32),
        top_p=torch.tensor([1.0, 1.0, 0.85, 0.9]),
        greedy_mask=torch.tensor([True, False, False, False]),
        seeded_rows=[(3, 4242, 7, 0.8, 16, 0.9)],
        all_non_greedy_seeded=False,
    )
    sampler = Sampler(device=torch.device("cpu"), vocab_size=vocab)
    drafts = torch.zeros((bs, k), dtype=torch.int64)

    # Compare full-vocab target probs vs sparse-support probs projected into [rows, vocab].
    dense_probs = sampler.probs(full_logits, args, drafts)
    assert dense_probs is not None
    sp_probs = sparse_support_probs(sup_vals, args, width)
    reconstructed = torch.zeros_like(dense_probs)
    reconstructed.scatter_(1, sup_ids, sp_probs)
    torch.testing.assert_close(reconstructed, dense_probs, atol=1e-5, rtol=1e-5)

    # Seeded row must match dense reject bit-for-bit!
    dense_out, dense_em = reject(full_logits, drafts, args, sampler)
    sp_out, sp_em = sparse_reject(sup_vals, sup_ids, drafts, args, sampler)
    assert torch.equal(sp_out[0], dense_out[0])  # greedy row
    assert torch.equal(sp_out[3], dense_out[3])  # seeded row bit-for-bit identical!
    assert int(sp_em[3]) == int(dense_em[3])

    # Monte Carlo KL=0.0 check for sparse_reject_with_draft_probs on a small vocab.
    V, K_q, N = 12, 4, 40_000
    logits_mc = torch.randn(2, V) * 1.5
    p_mc0 = pack_shard_topk(logits_mc[:, :6], max_top_k=6, vocab_start=0, vocab_count=6)
    p_mc1 = pack_shard_topk(logits_mc[:, 6:], max_top_k=6, vocab_start=6, vocab_count=6)
    sv_mc, si_mc = merge_shard_topk(
        torch.cat([p_mc0, p_mc1], dim=0), world=2, max_top_k=6
    )
    mc_args = BatchSamplingArgs(
        temperatures=torch.ones(N),
        top_k=torch.full((N,), 6, dtype=torch.int32),
        top_p=torch.full((N,), 0.9),
    )
    want_p = sparse_support_probs(
        sv_mc,
        BatchSamplingArgs(
            temperatures=torch.ones(1),
            top_k=torch.tensor([6], dtype=torch.int32),
            top_p=torch.tensor([0.9]),
        ),
        2,
    )
    want_full = torch.zeros(2, V)
    want_full.scatter_(1, si_mc, want_p)

    q_ids = (
        torch.tensor([[0, 2, 5, 11]], dtype=torch.int64).expand(N, 1, K_q).contiguous()
    )
    q_probs = torch.tensor([[0.4, 0.3, 0.2, 0.1]]).expand(N, 1, K_q).contiguous()
    picks = torch.multinomial(q_probs[0, 0], N, replacement=True)
    d_mc = q_ids[:, 0, :].gather(1, picks.unsqueeze(1))
    out_mc, em_mc = sparse_reject_with_draft_probs(
        sv_mc.repeat(N, 1), si_mc.repeat(N, 1), d_mc, q_ids, q_probs, mc_args
    )
    emp0 = torch.bincount(out_mc[:, 0], minlength=V).float() / N
    assert (emp0 - want_full[0]).abs().max() < 0.015
    acc_mask = em_mc == 1
    assert int(acc_mask.sum()) > 5000
    emp1 = torch.bincount(out_mc[acc_mask, 1], minlength=V).float() / int(
        acc_mask.sum()
    )
    assert (emp1 - want_full[1]).abs().max() < 0.02


def test_sparse_verify_eligibility_and_fallbacks():
    """Verify TP-symmetric eligibility gates fall back to full gather for grammar, logprobs, penalties, and top_k>64."""
    from freetoken.layers.embedding import ParallelLMHead
    from freetoken.spec.sparse_verify import sparse_verify_eligibility

    head = ParallelLMHead(256, 16, tp_size=2, tp_rank=0)
    empty_args = BatchSamplingArgs(temperatures=None)

    def check(sps: list[SamplingParams], args: BatchSamplingArgs = empty_args):
        reqs = [_make_req(i, sp) for i, sp in enumerate(sps)]
        batch = Batch(reqs=reqs, phase="verify", rows_per_req=4)
        return sparse_verify_eligibility(batch, args, head)

    assert check([SamplingParams(temperature=0.0)]) == (True, 1)
    assert check([SamplingParams(temperature=0.7, top_k=20, top_p=0.95)]) == (True, 20)
    assert check(
        [SamplingParams(temperature=0.0), SamplingParams(temperature=0.8, top_k=64)]
    ) == (True, 64)
    # Fallbacks required for KL=0.0:
    assert check([SamplingParams(temperature=0.7, top_k=-1)]) == (False, 0)
    assert check([SamplingParams(temperature=0.7, top_k=65)]) == (False, 0)
    assert check([SamplingParams(temperature=0.0, logprobs=True)]) == (False, 0)
    assert check(
        [
            SamplingParams(
                temperature=0.0,
                structured_output=StructuredOutputSpec(kind="json_object"),
            )
        ]
    ) == (False, 0)
    assert check([SamplingParams(temperature=0.7, top_k=20, min_p=0.05)]) == (False, 0)
    assert check(
        [SamplingParams(temperature=0.7, top_k=20, repetition_penalty=1.1)]
    ) == (False, 0)
    assert check([SamplingParams(temperature=0.7, top_k=20, presence_penalty=0.5)]) == (
        False,
        0,
    )
    assert check(
        [SamplingParams(temperature=0.7, top_k=20, allowed_token_ids=[1, 2, 3])]
    ) == (False, 0)
    assert check(
        [SamplingParams(temperature=0.0)],
        BatchSamplingArgs(temperatures=None, logprob_all_rows=True),
    ) == (False, 0)


def test_parallel_lm_head_defer_verify_gather_toggle():
    """ParallelLMHead.forward defers all_gather on verify batches only when _defer_verify_gather=True."""
    from freetoken.core import Context, set_global_ctx
    from freetoken.layers.embedding import ParallelLMHead

    vocab, hidden = 32, 8
    peers: dict[str, list[torch.Tensor | None]] = {
        "gather": [None, None],
        "reduce": [None, None],
    }
    h0 = ParallelLMHead(vocab, hidden, tp_size=2, tp_rank=0)
    h0._group = ParallelGroup(0, 2, impl=_SimTPImpl(0, peers))
    h0.weight = torch.randn(16, hidden)
    x = torch.randn(4, hidden)
    peers["gather"][1] = torch.randn(4, 16)

    batch = Batch(reqs=[_make_req(0, SamplingParams())], phase="verify", rows_per_req=4)
    ctx = Context(page_size=1)
    set_global_ctx(ctx)
    with ctx.forward_batch(batch):
        full = h0.forward(x)
        assert full.shape == (4, vocab)
        h0._defer_verify_gather = True
        local = h0.forward(x)
        assert local.shape == (4, 16)
        gathered = h0.gather_local_logits(local)
        torch.testing.assert_close(gathered, full)


def test_spec_runner_sparse_verify_and_fallback_e2e(monkeypatch):
    """SpecRunner.verify_step runs sparse gather on eligible TP=2 batches and falls back cleanly on logprobs/top_k=-1."""
    from freetoken.layers.embedding import ParallelLMHead
    from freetoken.spec.runner import SpecRunner

    torch.manual_seed(31)
    vocab, hidden, bs, k = 128, 16, 2, 3
    width = k + 1
    full_logits = torch.randn(bs * width, vocab) * 2.0
    shard0, shard1 = full_logits[:, :64].contiguous(), full_logits[:, 64:].contiguous()

    class _FakeEvent:
        def record(self, stream=None):
            pass

    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)

    peers: dict[str, list[torch.Tensor | None]] = {
        "gather": [None, None],
        "reduce": [None, None],
    }
    impl0 = _SimTPImpl(0, peers)
    group0 = ParallelGroup(0, 2, impl=impl0)
    head0 = ParallelLMHead(vocab, hidden, tp_size=2, tp_rank=0)
    head0._group = group0
    head0._defer_verify_gather = True

    post_calls: list[tuple[torch.Tensor, torch.Tensor]] = []
    runner = SpecRunner.__new__(SpecRunner)
    runner.k = k
    runner.device = torch.device("cpu")
    runner._tp_info = SimpleNamespace(rank=0, size=2, is_primary=lambda: True)
    runner._comm = group0
    runner._sparse_verify_head = head0
    runner._sparse_verify_count = 0
    runner._proposal = None
    runner._host = torch.zeros(bs + 1, k + 2, dtype=torch.int64)
    runner.proposer = SimpleNamespace(
        feature_sink=lambda b: None,
        post_verify=lambda b, out, em: post_calls.append((out.clone(), em.clone())),
    )
    runner.engine = SimpleNamespace(
        model=SimpleNamespace(lm_head=head0),
        sampler=Sampler(device=torch.device("cpu"), vocab_size=vocab),
        stream=None,
        forward_logits=lambda b: shard0,
    )

    # 1) Eligible greedy batch -> uses sparse verify (8 B/row all_gather instead of 256 B/row)
    reqs = [_make_req(0, SamplingParams()), _make_req(1, SamplingParams())]
    batch = Batch(reqs=reqs, phase="verify", rows_per_req=width)
    want_ids = full_logits.argmax(dim=-1).view(bs, width)
    batch.input_ids = torch.cat(
        [torch.zeros((bs, 1), dtype=torch.int32), want_ids[:, :k].to(torch.int32)],
        dim=1,
    ).reshape(-1)
    sample_args = runner.engine.sampler.prepare(batch)

    from freetoken.spec.sparse_verify import pack_shard_topk

    peers["gather"][1] = pack_shard_topk(
        shard1, max_top_k=1, vocab_start=64, vocab_count=64
    )
    peers["reduce"][1] = torch.zeros((bs, width + 1), dtype=torch.int32)
    out = runner.verify_step(batch, sample_args)
    assert runner._sparse_verify_count == 1
    assert impl0.all_gather_bytes[-1] == bs * width * 8
    assert torch.equal(out.next_tokens_gpu, want_ids)
    assert out.emitted_cpu.tolist() == [k, k]

    # 2) Ineligible logprobs batch -> falls back to full gather cleanly & produces exact logprobs
    reqs_lp = [
        _make_req(0, SamplingParams(logprobs=True, top_logprobs=2)),
        _make_req(1, SamplingParams()),
    ]
    batch_lp = Batch(reqs=reqs_lp, phase="verify", rows_per_req=width)
    batch_lp.input_ids = batch.input_ids.clone()
    sample_args_lp = runner.engine.sampler.prepare(batch_lp)
    peers["gather"][1] = shard1
    peers["reduce"][1] = torch.zeros((bs, width + 1), dtype=torch.int32)
    out_lp = runner.verify_step(batch_lp, sample_args_lp)
    assert runner._sparse_verify_count == 1  # fallback did NOT increment sparse count
    assert impl0.all_gather_bytes[-1] == shard0.nbytes
    assert torch.equal(out_lp.next_tokens_gpu, want_ids)
    assert out_lp.chosen_logprobs_cpu is not None
    want_lp0 = torch.log_softmax(full_logits[0], dim=-1)[want_ids[0, 0]]
    torch.testing.assert_close(
        out_lp.chosen_logprobs_cpu[0, 0], want_lp0, atol=1e-5, rtol=1e-5
    )


# ==============================================================================
# P0 #2: DFlash2 Draft Vocab Compression + 4-Bit Quantized Draft lm_head
# ==============================================================================


def test_w4_g32_quantize_dequantize_and_linear_accuracy():
    """Symmetric 4-bit group-32 quantization packs 2 nibbles/byte and preserves linear outputs accurately."""
    from freetoken.models.dflash.draft_head import (
        dequantize_w4_g32,
        quantize_w4_g32,
        w4a16_g32_linear,
    )

    torch.manual_seed(7)
    n, k = 128, 256
    w = torch.randn(n, k, dtype=torch.bfloat16) * 0.25
    w[5] = 0.0  # exact zero row must remain exact zero
    packed, scales = quantize_w4_g32(w)
    assert packed.shape == (n, k // 2) and packed.dtype == torch.uint8
    assert scales.shape == (n, k // 32) and scales.dtype == torch.float16
    recon = dequantize_w4_g32(packed, scales, out_dtype=torch.bfloat16)
    assert torch.equal(recon[5], torch.zeros(k, dtype=torch.bfloat16))
    rel_err = (recon.float() - w.float()).norm() / w.float().norm()
    assert float(rel_err) < 0.11
    cos = torch.nn.functional.cosine_similarity(
        recon.float().flatten(), w.float().flatten(), dim=0
    )
    assert float(cos) > 0.994

    x = torch.randn(4, k, dtype=torch.bfloat16)
    y_q4 = w4a16_g32_linear(x, packed, scales, out_dtype=torch.float32)
    recon_f32 = dequantize_w4_g32(packed, scales, out_dtype=torch.float32)
    y_ref = torch.nn.functional.linear(x.float(), recon_f32)
    torch.testing.assert_close(y_q4, y_ref, atol=1e-4, rtol=1e-4)


def test_compressed_draft_head_q4_and_vocab_q4_dynamic_context_and_tp2(tmp_path):
    """Test q4 & vocab_q4 modes, custom .bin vocab loading, dynamic context ring eviction, and TP=2 gather."""
    import struct

    from freetoken.layers.embedding import ParallelLMHead
    from freetoken.models.dflash.draft_head import (
        DFlashCompressedDraftHead,
        load_static_vocab_ids,
    )

    torch.manual_seed(19)
    vocab, hidden = 128, 64
    full_w = torch.randn(vocab, hidden, dtype=torch.bfloat16)
    # Give unlisted token 90 a strong alignment with query x[0].
    x = torch.randn(2, hidden, dtype=torch.bfloat16)
    full_w[90] = x[0] * 3.0

    # Test binary vocab file loader (.bin int32 format, matching PolyStrata draft_vocab.bin).
    bin_path = tmp_path / "draft_vocab.bin"
    static_ids = list(range(0, 48)) + list(range(120, 128))
    bin_path.write_bytes(struct.pack(f"<{len(static_ids)}i", *static_ids))
    assert load_static_vocab_ids(vocab, path=str(bin_path)) == static_ids

    # 1) Single-rank vocab_q4: before noting token 90, 90 is excluded; after note_tokens([90]), 90 wins top-1!
    head = ParallelLMHead(vocab, hidden, tp_size=1, tp_rank=0)
    head.weight = full_w.clone()
    orig_weight_snapshot = head.weight.clone()

    dh = DFlashCompressedDraftHead.build_from_lm_head(
        head,
        mode="vocab_q4",
        vocab_path=str(bin_path),
        ctx_rows=4,
        dtype=torch.bfloat16,
    )
    assert dh is not None
    assert dh.n_base == len(static_ids) and dh.ctx_capacity == 4
    # Target head weights MUST remain untouched (KL=0.0 guarantee).
    assert torch.equal(head.weight, orig_weight_snapshot)

    vals_before, ids_before = dh.local_top_k(x, k=4)
    assert 90 not in ids_before[0].tolist()

    staged = dh.note_tokens([10, 90, 90])  # 10 is already in base; 90 is staged once
    assert staged == 1
    vals_after, ids_after = dh.local_top_k(x, k=4)
    assert int(ids_after[0, 0]) == 90
    assert float(vals_after[0, 0]) > float(vals_before[0, 0])

    # Ring eviction check: staging 4 more unlisted tokens evicts the oldest slot (90).
    staged2 = dh.note_tokens([91, 92, 93, 94])
    assert staged2 == 4
    assert dh.vocab_map is not None and dh.vocab_map.active_context_count == 4
    _, ids_evicted = dh.local_top_k(x, k=4)
    assert 90 not in ids_evicted[0].tolist()

    # 2) Mode q4 on TP=2: scores full local shard in 4-bit and returns global ids matching target top-1.
    h0 = ParallelLMHead(vocab, hidden, tp_size=2, tp_rank=0)
    h1 = ParallelLMHead(vocab, hidden, tp_size=2, tp_rank=1)
    h0.weight = full_w[:64].clone()
    h1.weight = full_w[64:].clone()
    dh0 = DFlashCompressedDraftHead.build_from_lm_head(
        h0, mode="q4", dtype=torch.bfloat16
    )
    dh1 = DFlashCompressedDraftHead.build_from_lm_head(
        h1, mode="q4", dtype=torch.bfloat16
    )
    assert dh0 is not None and dh1 is not None
    assert dh0.n_base == 64 and dh1.n_base == 64 and dh0.ctx_capacity == 0
    v0, i0 = dh0.local_top_k(x, k=4)
    v1, i1 = dh1.local_top_k(x, k=4)
    # Token 90 sits in rank 1's shard [64..128) and must win rank 1's top-1 with global id 90.
    assert int(i1[0, 0]) == 90
    assert float(v1[0, 0]) > float(v0[0, 0])
    assert int(i0[0, 0]) < 64
