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


def test_parallel_lm_head_defer_verify_gather_toggle(monkeypatch):
    """ParallelLMHead.forward defers all_gather on verify batches only when _defer_verify_gather=True."""
    from freetoken import core
    from freetoken.core import Context, set_global_ctx
    from freetoken.layers.embedding import ParallelLMHead

    monkeypatch.setattr(core, "_GLOBAL_CTX", None)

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
    static_ids = list(range(48)) + list(range(120, 128))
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


# ==============================================================================
# P0 #4: Adaptive Draft Controller, MoE Batch Cap, Early Commit, Philox Gumbel-Max
# ==============================================================================


def test_adaptive_draft_controller_option_a_and_b():
    """Verify Option A EMA+hysteresis+probe, Option B sum-level calibration, dead-band, 16-round refresh, and PAVA."""
    from freetoken.spec.adaptive import AdaptiveDraftController, pava_nondecreasing

    # Disabled controller is pure passthrough (deterministic fixed-k / KLD mode).
    off = AdaptiveDraftController(
        enabled=False, algorithm="dflash", max_k=7, is_moe=True
    )
    assert off.draft_budget_for_batch(1, 7) == 7
    assert off.choose_single_verify_len([0.05, 0.05, 0.05]) == 3
    assert off.choose_batch_verify_lens([[0.1, 0.1], [0.9, 0.9]]) == [2, 2]

    # PAVA enforces non-decreasing latencies.
    assert pava_nondecreasing([3.0, 2.0, 5.0], [1.0, 1.0, 1.0]) == [2.5, 2.5, 5.0]

    # Option B sum-level calibration regression (matches warp34 38359cf).
    ctrl = AdaptiveDraftController(
        enabled=True, algorithm="dflash", max_k=7, is_moe=True
    )
    ctrl.draft_ms[1] = 1.0
    for t, ms in [(1, 3.6), (2, 4.2), (3, 4.8), (4, 5.5), (8, 7.3)]:
        ctrl.verify_ms[t] = ms
        ctrl.verify_seen[t] = 4
    ctrl.prob_calibration = 0.7
    confs = [0.46, 0.68, 0.56, 0.72, 0.73, 0.35, 0.31]
    assert ctrl.choose_single_verify_len(confs) == 3

    # 16-round forced full-block refresh overrides pruning on round 15, 31, ...
    ctrl.rounds_observed = 15
    assert ctrl.choose_single_verify_len(confs) == 7

    # Measure-before-prune: unmeasured full block returns full length.
    fresh = AdaptiveDraftController(
        enabled=True, algorithm="dflash", max_k=7, is_moe=True
    )
    assert fresh.choose_single_verify_len([0.05] * 7) == 7

    # 5% trim dead-band keeps full block on flat dense curve.
    dense = AdaptiveDraftController(
        enabled=True, algorithm="dflash", max_k=7, is_moe=False
    )
    dense.draft_ms[1] = 2.3
    for t in range(1, 9):
        dense.verify_ms[t] = 13.0 * (1.0 + 0.006 * (t - 1))
        dense.verify_seen[t] = 4
    dense.prob_calibration = 0.9
    assert (
        dense.choose_single_verify_len([0.35, 0.19, 0.66, 0.12, 0.55, 0.39, 0.10]) == 7
    )

    # Batched global survival ranking preserves contiguous prefix per request and favors confident req.
    batched = AdaptiveDraftController(
        enabled=True, algorithm="dflash", max_k=4, is_moe=True
    )
    batched.draft_ms[2] = 0.8
    for t in range(2, 11):
        batched.verify_ms[t] = 3.0 + 0.8 * (t - 2)
        batched.verify_seen[t] = 4
    keep = batched.choose_batch_verify_lens(
        [[0.05, 0.05, 0.05, 0.05], [0.95, 0.95, 0.95, 0.95]]
    )
    assert keep[1] > keep[0]

    # Option A drops to budget=0 on sustained 0 acceptance, then probes after 16 zero rounds.
    opt_a = AdaptiveDraftController(
        enabled=True, algorithm="dflash", max_k=7, is_moe=True
    )
    for _ in range(12):
        opt_a.observe_round(
            batch_size=8,
            total_drafted=8 * 7,
            total_verify_tokens=8 * 8,
            draft_ms=1.5,
            verify_ms=12.0,
            accepted_per_req=[0] * 8,
        )
    assert opt_a.current_steps_for_batch(8) == 0
    assert opt_a.draft_budget_for_batch(8, 7) == 0
    for _ in range(16):
        opt_a.observe_round(
            batch_size=8,
            total_drafted=0,
            total_verify_tokens=8,
            draft_ms=0.0,
            verify_ms=4.0,
            accepted_per_req=[0] * 8,
        )
    assert opt_a.draft_budget_for_batch(8, 7) > 0  # periodic probe fires!


def test_dflash_one_row_verify_spec_max_batch_and_ring_recovery(monkeypatch):
    """DFlashProposer unlocks --speculative-max-batch-size / FREETOKEN_SPEC_MAX_BATCH and recovers context ring."""
    import freetoken.spec.runner as runner_mod
    from freetoken.kvcache.linear_state_pool import LinearStatePool
    from freetoken.models.config import LinearGatedDeltaGroupConfig
    from freetoken.spec.dflash.proposer import DFlashProposer
    from freetoken.spec.dflash.window import DFlashWindow
    from freetoken.spec.runner import SpecRunner

    assert DFlashProposer.one_row_verify is True

    # Verify FREETOKEN_SPEC_MAX_BATCH=auto leaves C=8 uncapped on 512E DFlash2 MoE
    # (break-even >= 15 on sm_89), caps when max_running_req exceeds break-even, and leaves dense None.
    stub_cls = SimpleNamespace(
        adjust_config=lambda c, o: None,
        num_steps=lambda c: (7, 7),
        one_row_verify=True,
        __name__="DFlashProposer",
    )
    monkeypatch.setattr(runner_mod, "proposer_class", lambda c: stub_cls)
    monkeypatch.setenv("FREETOKEN_SPEC_MAX_BATCH", "auto")

    moe_cfg = SimpleNamespace(
        speculative_algorithm="dflash",
        speculative_num_steps=7,
        max_running_req=8,
        speculative_max_batch_size=None,
        model_config=SimpleNamespace(num_experts=512, num_experts_per_tok=10),
    )
    SpecRunner.adjust_config(moe_cfg, lambda k, v: setattr(moe_cfg, k, v))
    assert moe_cfg.speculative_max_batch_size is None

    moe_cfg_large = SimpleNamespace(
        speculative_algorithm="dflash",
        speculative_num_steps=7,
        max_running_req=32,
        speculative_max_batch_size=None,
        model_config=SimpleNamespace(num_experts=512, num_experts_per_tok=10),
    )
    SpecRunner.adjust_config(moe_cfg_large, lambda k, v: setattr(moe_cfg_large, k, v))
    assert moe_cfg_large.speculative_max_batch_size is not None
    assert 8 < moe_cfg_large.speculative_max_batch_size < 32

    dense_cfg = SimpleNamespace(
        speculative_algorithm="dflash",
        speculative_num_steps=7,
        max_running_req=8,
        speculative_max_batch_size=None,
        model_config=SimpleNamespace(num_experts=0),
    )
    SpecRunner.adjust_config(dense_cfg, lambda k, v: setattr(dense_cfg, k, v))
    assert dense_cfg.speculative_max_batch_size is None

    monkeypatch.setenv("FREETOKEN_SPEC_MAX_BATCH", "3")
    explicit_cfg = SimpleNamespace(
        speculative_algorithm="dflash",
        speculative_num_steps=7,
        max_running_req=8,
        speculative_max_batch_size=None,
        model_config=SimpleNamespace(num_experts=0),
    )
    SpecRunner.adjust_config(explicit_cfg, lambda k, v: setattr(explicit_cfg, k, v))
    assert explicit_cfg.speculative_max_batch_size == 3

    # Verify narrow 1-row post_verify + context-ring gap recovery from DFlashWindow.
    W, H, BLOCK = 8, 8, 4
    R = DFlashWindow.length(W, BLOCK)
    grp = LinearGatedDeltaGroupConfig(
        name="linear",
        layer_ids=(0,),
        num_key_heads=1,
        num_value_heads=2,
        key_head_dim=4,
        value_head_dim=4,
        conv_kernel_dim=2,
        output_gate="silu",
    )
    specs = DFlashWindow.slot_specs(R, H)
    pool = LinearStatePool(
        group=grp,
        num_slots=4,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        tp_size=1,
        slot_states=specs,
    )
    window = DFlashWindow({s.name: pool.slot_state(s.name) for s in specs}, R, H)

    stored_calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    proposer = DFlashProposer.__new__(DFlashProposer)
    proposer.device = torch.device("cpu")
    proposer.block = BLOCK
    proposer.k = BLOCK - 1
    proposer.hidden = H
    proposer.window = window
    proposer.dflash_ring = SimpleNamespace(ring_len=R)
    proposer.draft_config = SimpleNamespace(window=W)
    proposer.aux_buf = torch.randn(16, H, dtype=torch.bfloat16)
    proposer._inject_graphs = {}
    proposer._inject_graphs_narrow = {}
    proposer._ring_written_hi = {0: 5}
    proposer._early_committed_batch = None
    proposer.draft = SimpleNamespace(
        context_rows=lambda f: f,
        store_context=lambda ctx, pos, rows, ring: stored_calls.append(
            (ctx.clone(), pos.clone(), rows.clone())
        ),
    )

    # 1) Narrow 1-row post_verify injects exactly 1 row per request (not `block` rows!).
    req0 = _make_req(0, SamplingParams())
    req0.table_idx = 0
    req0.cached_len = 5
    req0.linear_slot_idx = 1
    req1 = _make_req(1, SamplingParams())
    req1.table_idx = 1
    req1.cached_len = 3
    req1.linear_slot_idx = 2
    batch_narrow = Batch(reqs=[req0, req1], phase="verify", rows_per_req=1)
    batch_narrow.padded_reqs = [req0, req1]
    batch_narrow.active_table_idx = torch.tensor([0, 1], dtype=torch.int64)
    batch_narrow.positions = torch.tensor([5, 3], dtype=torch.int32)
    proposer.post_verify(batch_narrow, torch.zeros(2, 1), torch.zeros(2))
    assert len(stored_calls) == 1
    assert stored_calls[0][1].tolist() == [5, 3]
    assert stored_calls[0][2].tolist() == [0, 1]
    assert proposer._ring_written_hi[0] == 6 and proposer._ring_written_hi[1] == 4

    # 2) Simulate a gap in ring (e.g. positions 6..8 present in window, ring_written_hi lagged at 6).
    extra_ctx = torch.randn(3, H, dtype=torch.bfloat16)
    window.write(
        extra_ctx,
        torch.tensor([6, 7, 8], dtype=torch.int32),
        torch.tensor([1, 1, 1], dtype=torch.int64),
    )
    req0.cached_len = 9
    proposer._maybe_recover_ring([req0])
    assert len(stored_calls) == 2
    assert stored_calls[1][1].tolist() == [6, 7, 8]
    torch.testing.assert_close(stored_calls[1][0], extra_ctx)
    assert proposer._ring_written_hi[0] == 9


def test_philox_gumbel_max_exact_distribution_and_coupling_boost():
    """Philox4x32 Gumbel-Max preserves exact target distribution (KL=0.0), preserves seeded rows, and boosts accept rate."""
    from freetoken.spec.gumbel import (
        gumbel_argmax_support,
        gumbel_reject,
        gumbel_select_candidates,
        philox_gumbel_noise,
        philox_uniform_scalar,
        sparse_gumbel_reject,
    )
    from freetoken.spec.rejection import reject

    # 1) Scalar vs vectorized Philox consistency and open-interval bounds.
    seed, pos = 0x123456789ABCDEF, 42
    ids = torch.arange(16, dtype=torch.int64)
    vec_g = philox_gumbel_noise(
        torch.tensor(seed, dtype=torch.int64),
        torch.tensor(pos, dtype=torch.int64),
        ids,
    )
    for vid in range(16):
        u = philox_uniform_scalar(seed, pos, vid)
        assert 0.0 < u < 1.0
        # 24-bit vectorized uniform matches 52-bit scalar within ~1e-5 on Gumbel scale.
        scalar_g = -torch.log(-torch.log(torch.tensor(u, dtype=torch.float64))).float()
        assert abs(float(vec_g[vid]) - float(scalar_g)) < 5e-4

    # 2) Permutation invariance: permuting candidate order does not change Gumbel-Max winner.
    p_row = torch.tensor([[0.15, 0.35, 0.25, 0.25]])
    sids = torch.tensor([[10, 20, 30, 40]])
    perm = torch.tensor([[2, 0, 3, 1]])
    w1 = gumbel_argmax_support(p_row, sids, torch.tensor([seed]), torch.tensor([pos]))
    w2 = gumbel_argmax_support(
        p_row.gather(1, perm),
        sids.gather(1, perm),
        torch.tensor([seed]),
        torch.tensor([pos]),
    )
    assert int(w1[0]) == int(w2[0])

    # 3) Exact target marginal distribution (KL=0.0) on both dense & sparse Gumbel verify + 100% self-coupling.
    torch.manual_seed(99)
    V, k, N = 8, 2, 30_000
    target_logits = torch.randn(k + 1, V) * 1.4
    target_p = torch.softmax(target_logits, dim=-1)
    seeds = torch.arange(1, N + 1, dtype=torch.int64) * 2654435761
    starts = torch.full((N,), 10, dtype=torch.int64)

    # Coupled drafts drawn from identical distribution q == p MUST accept 100% of drafts!
    cands = (
        torch.arange(V, dtype=torch.int64).view(1, 1, V).expand(N, k, V).contiguous()
    )
    draft_scores = target_logits[:k].unsqueeze(0).expand(N, k, V).contiguous()
    coupled_drafts, _ = gumbel_select_candidates(
        cands,
        draft_scores,
        torch.ones(N),
        torch.zeros(N, dtype=torch.bool),
        seeds,
        starts,
    )
    args = BatchSamplingArgs(temperatures=torch.ones(N))
    sampler = Sampler(device=torch.device("cpu"), vocab_size=V)
    dense_out, dense_em = gumbel_reject(
        target_logits.repeat(N, 1), coupled_drafts, args, sampler, seeds, starts
    )
    assert int((dense_em == k).sum()) == N  # 100% coupled acceptance when q == p!

    # Compare empirical marginals against exact target_p (KL = 0.0).
    for slot in range(k + 1):
        emp = torch.bincount(dense_out[:, slot], minlength=V).float() / N
        assert (emp - target_p[slot]).abs().max() < 0.015

    # Sparse Gumbel verify MUST match dense Gumbel verify bit-for-bit when top_k covers support!
    sup_vals, sup_ids = torch.topk(target_logits, k=V, dim=-1, sorted=True)
    sp_out, sp_em = sparse_gumbel_reject(
        sup_vals.repeat(N, 1), sup_ids.repeat(N, 1), coupled_drafts, args, seeds, starts
    )
    assert torch.equal(sp_out, dense_out)
    assert torch.equal(sp_em, dense_em)

    # Uncoupled independent drafts accept far less than coupled drafts on slightly perturbed q.
    noisy_scores = draft_scores + 0.15 * torch.randn_like(draft_scores)
    coupled_noisy, _ = gumbel_select_candidates(
        cands,
        noisy_scores,
        torch.ones(N),
        torch.zeros(N, dtype=torch.bool),
        seeds,
        starts,
    )
    uncoupled_noisy, _ = gumbel_select_candidates(
        cands,
        noisy_scores,
        torch.ones(N),
        torch.zeros(N, dtype=torch.bool),
        seeds + 999999,
        starts,
    )
    _, em_coupled = gumbel_reject(
        target_logits.repeat(N, 1), coupled_noisy, args, sampler, seeds, starts
    )
    _, em_uncoupled = gumbel_reject(
        target_logits.repeat(N, 1), uncoupled_noisy, args, sampler, seeds, starts
    )
    assert float(em_coupled.float().mean()) > float(em_uncoupled.float().mean()) + 0.5

    # Explicitly seeded rows keep bit-for-bit parity with standard inverse-CDF reject.
    mixed_args = BatchSamplingArgs(
        temperatures=torch.tensor([0.8, 0.8]),
        seeded_rows=[(1, 7777, 5, 0.8, V, 1.0)],
        all_non_greedy_seeded=False,
    )
    d2 = torch.zeros((2, k), dtype=torch.int64)
    ref_out, ref_em = reject(target_logits.repeat(2, 1), d2, mixed_args, sampler)
    g_out, g_em = gumbel_reject(
        target_logits.repeat(2, 1),
        d2,
        mixed_args,
        sampler,
        torch.tensor([111, 222]),
        torch.tensor([5, 5]),
    )
    assert torch.equal(g_out[1], ref_out[1])
    assert int(g_em[1]) == int(ref_em[1])


# ==============================================================================
# P0 #5: CPU Suffix Automaton & Lazy JSON/Diff Shadow Matcher
# ==============================================================================


def test_suffix_drafter_raw_cursor_and_tail_grafting():
    """3-gram + 6-gram + O(1) cursor hint proposes exact code continuations and supports propose_after grafting."""
    from freetoken.spec.suffix import SuffixDrafter

    d = SuffixDrafter(min_match=4, max_match=16, enable_shadow=False)
    prompt = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]
    d.append(prompt)
    # Output starts repeating prompt prefix [10, 20, 30, 40, 50, 60]
    d.append([999, 10, 20, 30, 40, 50, 60])
    toks, mlen, src = d.propose(5)
    assert src == 1 and mlen == 6
    assert toks == [70, 80, 90, 100, 110]

    # Mode B: propose_after grafts suffix tails past a 2-token DFlash prefix.
    d2 = SuffixDrafter(min_match=4, max_match=16, enable_shadow=False)
    d2.append(prompt)
    d2.append([999, 10, 20])
    graft, glen, gsrc = d2.propose_after([30, 40], 4)
    assert gsrc == 1 and glen == 4
    assert graft == [50, 60, 70, 80]


def test_suffix_lazy_json_and_diff_shadow_sam_with_latex_rejection():
    """Lazy JSON & diff shadow SAMs recover BPE-shifted copies, reject LaTeX macros, and silence after 8 misses."""
    from freetoken.spec.suffix import (
        DiffCueState,
        JsonCueState,
        ShadowCodec,
        ShadowSam,
        SilenceTracker,
        SuffixDrafter,
        shadow_json_escape,
    )

    # 1) JsonCueState rejects LaTeX macros (\nabla, \neq, \\n) without JSON framing, triggers on {"k": "...\n
    jc = JsonCueState()
    jc.feed_piece(r"Consider $\nabla f(x) \neq 0$ and \\newline here.")
    assert not jc.triggered
    jc.feed_piece('{"code": "line1\\n')
    assert jc.triggered

    # 2) DiffCueState triggers on unified diff hunk header "@@ -" and file headers.
    dc = DiffCueState()
    dc.feed_piece("plain prose with - and + scattered far apart")
    assert not dc.triggered
    dc.feed_piece("\n@@ -10,4 +10,5 @@\n")
    assert dc.triggered

    # 3) SilenceTracker silences for 16 rounds after 8 consecutive 0-accept proposals.
    st = SilenceTracker()
    for _ in range(8):
        assert not st.check_and_tick()
        st.observe(proposed=4, accepted=0)
    assert st.silent_for == 16
    for _ in range(16):
        assert st.check_and_tick()
    assert not st.check_and_tick()

    # 4) ShadowSam linear-time build + match recovers JSON-escaped BPE-shifted prompt copies!
    # Simple byte-level codec where each char is its ord() token id, so "\n" -> [10] raw vs [92, 110] escaped!
    codec = ShadowCodec(
        piece=lambda tid: chr(tid) if 0 <= tid < 128 else None,
        decode=lambda ids: "".join(chr(i) for i in ids if 0 <= i < 128),
        encode=lambda s: [ord(c) for c in s],
    )
    raw_prompt = 'def foo():\n    return "hi"\n'
    assert shadow_json_escape(raw_prompt) == 'def foo():\\n    return \\"hi\\"\\n'

    sd = SuffixDrafter(
        min_match=4, max_match=32, shadow_codec=codec, enable_shadow=True
    )
    p_ids = codec.encode(raw_prompt)
    sd.set_prompt_len(len(p_ids))
    sd.append(p_ids)
    # Reply emits JSON-escaped start of prompt: raw token match breaks across "\n" vs "\\n",
    # so the lazy JSON ShadowSam must fire and complete '    return \"hi\"\\n'!
    reply_ids = codec.encode('{"code":"def foo():\\n')
    sd.append(reply_ids)
    toks, mlen, src = sd.propose(8)
    assert src == 3 and mlen >= 6
    assert codec.decode(toks) == "    retu"

    # Diff shadow SAM: unified diff reply "+def foo():\n" recovers "+    return \"hi\"\n".
    sd_diff = SuffixDrafter(
        min_match=4, max_match=32, shadow_codec=codec, enable_shadow=True
    )
    sd_diff.set_prompt_len(len(p_ids))
    sd_diff.append(p_ids)
    diff_reply = codec.encode("@@ -1,2 +1,2 @@\n+def foo():\n+")
    sd_diff.append(diff_reply)
    dtoks, dlen, dsrc = sd_diff.propose(8)
    assert dsrc == 4 and dlen >= 6
    assert codec.decode(dtoks) == "    retu"

    # Direct ShadowSam check with sentinel boundary.
    sam = ShadowSam()
    sam.build([1, 2, 3, 4, 5, -1, 1, 2, 3, 9])
    ml, cp = sam.match([1, 2, 3], min_match=3, max_match=8)
    assert ml == 3 and sam.emit(cp, 4) == [9]


def test_spec_runner_suffix_mode_a_gpu_bypass_and_mixed_splice():
    """Mode A skips GPU proposer completely when all reqs match; mixed batches splice hits with zero GPU sync."""
    from freetoken.spec.proposer import SpecProposal
    from freetoken.spec.runner import SpecRunner
    from freetoken.spec.suffix import SuffixDraftManager

    k = 4
    gpu_calls = 0

    def fake_propose(reqs, rows, pending):
        nonlocal gpu_calls
        gpu_calls += 1
        bs = len(reqs)
        toks = torch.full((bs, k), 777, dtype=torch.int64)
        q_ids = (
            torch.arange(k * 2, dtype=torch.int64)
            .view(1, k, 2)
            .expand(bs, k, 2)
            .clone()
        )
        q_probs = torch.full((bs, k, 2), 0.5)
        return SpecProposal(toks, q_ids, q_probs)

    runner = SpecRunner.__new__(SpecRunner)
    runner.k = k
    runner.device = torch.device("cpu")
    runner._comm = None
    runner._adaptive = None
    runner._suffix = SuffixDraftManager(
        enabled=True, min_match=4, bypass_min=6, enable_shadow=False
    )
    runner.proposer = SimpleNamespace(propose=fake_propose)
    runner._proposal = None
    runner._propose_bufs = None
    runner._propose_buf_idx = 0
    runner.engine = None

    # Req 0 has strong 6-token suffix match -> continuation [70, 80, 90, 100].
    seq0 = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 999, 10, 20, 30, 40, 50, 60]
    req0 = _make_req(0, SamplingParams(), input_ids=seq0)
    token_pool = torch.zeros((4, 32), dtype=torch.int32)
    token_pool[0, req0.cached_len] = seq0[-1]

    # Mode A: solo strong match -> GPU proposer is NOT called!
    runner.propose_into([req0], token_pool)
    assert gpu_calls == 0
    assert runner._suffix.bypass_steps == 1
    assert runner._proposal is not None and runner._proposal.draft_support_probs is None
    assert runner._proposal.draft_token_ids[0].tolist() == [70, 80, 90, 100]
    assert token_pool[0, req0.cached_len + 1 : req0.cached_len + 1 + k].tolist() == [
        70,
        80,
        90,
        100,
    ]

    # Mixed batch (req0 hits, req1 misses): GPU proposer runs once, req0 is spliced & its q zeroed (one-hot KL=0.0).
    req1 = _make_req(1, SamplingParams(temperature=0.7), input_ids=[1, 2, 3, 4, 5])
    token_pool[1, req1.cached_len] = 5
    runner.propose_into([req0, req1], token_pool)
    assert gpu_calls == 1
    assert runner._proposal.draft_token_ids[0].tolist() == [70, 80, 90, 100]
    assert runner._proposal.draft_token_ids[1].tolist() == [777, 777, 777, 777]
    assert float(runner._proposal.draft_support_probs[0].sum()) == 0.0
    assert float(runner._proposal.draft_support_probs[1, 0].sum()) == 1.0


# ==============================================================================
# P0 #11 Spec Fixes + P1 #13 DFlash2 Kernels
# ==============================================================================


def test_dflash_max_len_kv_write_guard_ring_and_window():
    """Positions >= max_pos (or < 0) never overwrite earlier valid ring or DFlashWindow slots (vllm 9141342719)."""
    from freetoken.kernel.triton.dflash import norm_rope_store
    from freetoken.spec.dflash.window import DFlashWindow

    max_pos, ring_len, num_layers, num_rows = 128, 32, 1, 2
    num_q, num_kv, head_dim = 2, 1, 16
    ring_k = torch.zeros(
        num_layers, num_rows, ring_len, num_kv, head_dim, dtype=torch.bfloat16
    )
    ring_v = torch.zeros_like(ring_k)
    cos_sin = torch.ones(max_pos, head_dim, dtype=torch.float32)
    q_norm = torch.ones(head_dim, dtype=torch.bfloat16)
    k_norms = torch.ones(num_layers, head_dim, dtype=torch.bfloat16)

    # First store valid position 96 -> slot 96 % 32 == 0!
    src_valid = (
        torch.ones(1, (num_q + 2 * num_kv) * head_dim, dtype=torch.bfloat16) * 2.0
    )
    q_out = torch.zeros(1, num_q * head_dim, dtype=torch.bfloat16)
    norm_rope_store(
        src_valid,
        num_layers=num_layers,
        num_q_heads=num_q,
        q_out=q_out,
        q_norm=q_norm,
        k_norms=k_norms,
        cos_sin=cos_sin,
        positions=torch.tensor([96], dtype=torch.int32),
        rows=torch.tensor([0], dtype=torch.int64),
        ring_k=ring_k,
        ring_v=ring_v,
        layer0=0,
        eps=1e-6,
        max_pos=max_pos,
    )
    saved_k = ring_k[0, 0, 0].clone()
    saved_v = ring_v[0, 0, 0].clone()
    assert float(saved_v.abs().sum()) > 0

    # Now attempt to write pos=128 (== max_pos -> 128 % 32 == 0!) and pos=-1: MUST NOT overwrite slot 0!
    src_oob = torch.ones(2, (num_q + 2 * num_kv) * head_dim, dtype=torch.bfloat16) * 9.0
    q_out2 = torch.zeros(2, num_q * head_dim, dtype=torch.bfloat16)
    norm_rope_store(
        src_oob,
        num_layers=num_layers,
        num_q_heads=num_q,
        q_out=q_out2,
        q_norm=q_norm,
        k_norms=k_norms,
        cos_sin=cos_sin,
        positions=torch.tensor([128, -1], dtype=torch.int32),
        rows=torch.tensor([0, 0], dtype=torch.int64),
        ring_k=ring_k,
        ring_v=ring_v,
        layer0=0,
        eps=1e-6,
        max_pos=max_pos,
    )
    assert torch.equal(ring_k[0, 0, 0], saved_k)
    assert torch.equal(ring_v[0, 0, 0], saved_v)

    # Also verify DFlashWindow.write(max_pos=128) protects slot 96 % 32 == 0 from pos=128!
    R, H = 32, 8
    win_tensor = torch.zeros(2, R, H, dtype=torch.bfloat16)
    win = DFlashWindow({DFlashWindow.NAME: win_tensor}, R, H)
    good = torch.full((1, H), 3.0, dtype=torch.bfloat16)
    win.write(
        good, torch.tensor([96], dtype=torch.int32), torch.tensor([0]), max_pos=128
    )
    bad = torch.full((2, H), 99.0, dtype=torch.bfloat16)
    win.write(
        bad,
        torch.tensor([128, -2], dtype=torch.int32),
        torch.tensor([0, 0]),
        max_pos=128,
    )
    assert torch.equal(win_tensor[0, 0], good[0])


def test_dflash_fused_conv_residual_norm_and_gsub_and_commit_block(monkeypatch):
    """Verify fused conv+res+norm parity, G_SUB=4 sm_89 subgrouping, and 1-launch commit block helpers."""
    from freetoken.kernel.triton.dflash import (
        dflash_accept_and_pack,
        dflash_chain_accept_indices,
        dflash_commit_block,
        grouped_conv,
        grouped_conv_residual_norm,
        ring_attention_workspace,
        ring_attn_subgroups,
    )

    # 1) Fused conv + residual + RMSNorm matches unfused grouped_conv + residual add + RMSNorm exactly.
    torch.manual_seed(55)
    bs, block, hidden, taps, group_size = 2, 4, 64, 2, 16
    n = bs * block
    groups = hidden // group_size
    x = torch.randn(n, hidden, dtype=torch.bfloat16)
    coef = torch.randn(n, taps, groups, dtype=torch.bfloat16)
    base = torch.randn(taps, hidden, dtype=torch.bfloat16)
    residual = torch.randn(n, hidden, dtype=torch.bfloat16)
    norm_w = (1.0 + 0.1 * torch.randn(hidden)).to(torch.bfloat16)
    eps = 1e-6

    # Unfused reference
    conv_ref = grouped_conv(x, coef, base, block, group_size)
    res_ref = (residual.float() + conv_ref.float()).to(torch.bfloat16)
    rf = res_ref.float()
    out_ref = (
        rf * torch.rsqrt(rf.pow(2).mean(dim=-1, keepdim=True) + eps) * norm_w.float()
    ).to(torch.bfloat16)

    # Fused
    res_fused = residual.clone()
    out_fused, res_ret = grouped_conv_residual_norm(
        x, coef, base, res_fused, norm_w, eps, block, group_size, write_residual=True
    )
    assert res_ret is res_fused
    assert torch.equal(res_fused, res_ref)
    assert torch.equal(out_fused, out_ref)

    # 2) G_SUB=4 splits Qwen3.8/Qwen4 GROUP=8 into 2 subgroups of 4 while keeping workspace exact.
    monkeypatch.setenv("FREETOKEN_DFLASH_GSUB", "4")
    assert ring_attn_subgroups(8) == (4, 2)
    ws4 = ring_attention_workspace(4, 8, 16, 2, 128, 256, torch.device("meta"))
    monkeypatch.setenv("FREETOKEN_DFLASH_GSUB", "0")
    assert ring_attn_subgroups(8) == (8, 1)
    ws0 = ring_attention_workspace(4, 8, 16, 2, 128, 256, torch.device("meta"))
    assert (
        ws4[0].shape == ws0[0].shape
    )  # exact same partial buffer size, 2x smaller BLOCK_M per CTA!

    # 3) 1-launch committed block helpers (sglang 1b38828fea).
    drafts = torch.tensor([[10, 20, 30], [10, 99, 30], [88, 20, 30]], dtype=torch.int64)
    target = torch.tensor(
        [[10, 20, 30, 40], [10, 21, 30, 40], [11, 20, 30, 40]], dtype=torch.int64
    )
    out, emitted, packed = dflash_accept_and_pack(target, drafts)
    assert emitted.tolist() == [3, 1, 0]
    assert torch.equal(out, target)
    assert torch.equal(packed[:, :4], target) and torch.equal(packed[:, 4], emitted)

    bonus = torch.tensor([40, 21, 11], dtype=torch.int64)
    c_out, c_packed = dflash_commit_block(drafts, emitted, bonus)
    assert c_out[0].tolist() == [10, 20, 30, 40]
    assert c_out[1, :2].tolist() == [10, 21]
    assert c_out[2, :1].tolist() == [11]
    assert torch.equal(c_packed[:, 4], emitted)

    indices = dflash_chain_accept_indices(emitted, block_size=4)
    assert indices.tolist() == [
        [0, 1, 2, 3],
        [4, 5, -1, -1],
        [8, -1, -1, -1],
    ]


def test_spec_runner_double_buffered_timing_events_tp1_and_tp2():
    """Verify SpecRunner measures pending['timing_events'] on TP=1 and keeps Round N events intact during Round N+1 on TP=2."""
    from freetoken.spec.runner import SpecRunner

    class _FakeCudaEvent:
        def __init__(self, label: str, ready: bool = True, stamp: float = 0.0):
            self.label = label
            self.ready = ready
            self.stamp = stamp

        def query(self) -> bool:
            return self.ready

        def elapsed_time(self, other: _FakeCudaEvent) -> float:
            return float(other.stamp - self.stamp)

    observed: list[tuple[float, float]] = []

    runner = object.__new__(SpecRunner)
    runner.device = SimpleNamespace(type="cuda")
    runner.k = 3
    slot0 = (
        _FakeCudaEvent("d0s", True, 1.0),
        _FakeCudaEvent("d0e", True, 2.5),
        _FakeCudaEvent("v0s", True, 3.0),
        _FakeCudaEvent("v0e", True, 7.0),
    )
    slot1 = (
        _FakeCudaEvent("d1s", False, 10.0),
        _FakeCudaEvent("d1e", False, 19.0),
        _FakeCudaEvent("v1s", False, 20.0),
        _FakeCudaEvent("v1e", False, 35.0),
    )
    runner._timing_events_ring = [slot0, slot1]
    runner._timing_events_idx = 0
    runner._active_timing_events = None
    runner._suffix = None
    runner._adaptive = SimpleNamespace(
        enabled=True,
        observe_round=lambda **kw: observed.append((kw["draft_ms"], kw["verify_ms"])),
    )

    # TP=1: Round 0 selects slot0; _flush_pending_round must measure slot0 even after clearing _pending_round.
    ev0 = runner._select_round_timing_events()
    assert ev0 is slot0
    runner._pending_round = {
        "bs": 1,
        "reqs": [],
        "total_drafted": 3,
        "total_verify": 4,
        "emitted_host": torch.tensor([2], dtype=torch.int64),
        "has_draft": True,
        "timing_events": ev0,
        "cpu_draft_ms": 99.0,
        "cpu_verify_ms": 99.0,
    }
    runner._flush_pending_round()
    assert runner._pending_round is None
    assert observed == [(1.5, 4.0)]

    # TP=2: Round N holds slot1 while Round N+1 selects slot0 (in-flight); measuring Round N reads slot1, not slot0.
    ev_n = runner._select_round_timing_events()
    assert ev_n is slot1
    slot1[1].ready = True
    slot1[3].ready = True
    prev_for_tp = {
        "has_draft": True,
        "timing_events": ev_n,
        "cpu_draft_ms": 0.1,
        "cpu_verify_ms": 0.2,
    }
    ev_next = runner._select_round_timing_events()
    assert ev_next is slot0
    assert runner._measure_pending_timings_for(prev_for_tp) == (9.0, 15.0)


def test_dflash_post_verify_orders_ctx_stream_after_early_commit():
    """DFlashProposer.post_verify must order ctx.stream after _early_commit_done when early commit handled batch."""
    from freetoken.spec.dflash.proposer import DFlashProposer

    waited: list[object] = []

    class _FakeStream:
        def wait_event(self, ev):
            waited.append(ev)

    fake_done = object()
    stream = _FakeStream()
    prop = object.__new__(DFlashProposer)
    prop.block = 4
    prop.ctx = SimpleNamespace(stream=stream)
    prop._ring_written_hi = {}
    prop._early_commit_done = fake_done
    prop._early_commit_inflight = True
    batch = SimpleNamespace(reqs=[], rows_per_req=4)
    prop._early_committed_batch = batch
    prop._run_inject = lambda _b: (_ for _ in ()).throw(
        AssertionError("_run_inject must not re-run after early commit")
    )

    prop.post_verify(batch, torch.zeros((1, 4)), torch.zeros((1,)))
    assert prop._early_committed_batch is None
    assert prop._early_commit_inflight is False
    assert waited == [fake_done]
