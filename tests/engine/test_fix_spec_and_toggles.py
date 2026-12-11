"""Regression tests for Dec 9 speculative-decoding fixes and toggle audits.

Covers:
  - Task A: FREETOKEN_SPEC_MAX_BATCH=auto MoE break-even scaling (keeps C=8 enabled on Qwen3.8/Qwen4 sm_89)
  - Task B.1: DFLASH_DRAFT_HEAD=vocab_q4 TP=2 balanced static vocab sharding, ctx ring sizing,
    batched non-blocking note_tokens staging, and sm_89 Triton W4A16 GEMM compilation
  - Task B.2: SUFFIX_DRAFT eager local codec preload, O(delta) sync_history_tensor, pinned staging,
    and GUMBEL_VERIFY 1-launch Triton support/selector kernels + CUDA-graph-captured Gumbel path
  - Task C: LinearVerifyScratch deferred-commit control table hygiene & safe env.py defaults
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from freetoken.core import SamplingParams


def _run_two_phase_tp_rebalance(heads, mode, vocab_path, ctx_rows, dtype):
    """Run ``DFlashCompressedDraftHead.build_from_lm_head`` across N simulated TP ranks using threads."""
    import threading

    tp_size = len(heads)
    barrier = threading.Barrier(tp_size)
    slot_tensors: list[torch.Tensor | None] = [None] * tp_size
    results: list = [None] * tp_size
    errors: list[BaseException] = []

    class _RankComm:
        def __init__(self, rank: int) -> None:
            self.rank = rank
            self.size = tp_size

        def all_gather(self, x: torch.Tensor) -> torch.Tensor:
            slot_tensors[self.rank] = x.clone()
            barrier.wait()
            gathered = torch.cat([t for t in slot_tensors if t is not None], dim=0)
            barrier.wait()
            return gathered

    from freetoken.models.dflash.draft_head import DFlashCompressedDraftHead

    def worker(rank: int) -> None:
        try:
            results[rank] = DFlashCompressedDraftHead.build_from_lm_head(
                heads[rank],
                mode=mode,
                vocab_path=vocab_path,
                ctx_rows=ctx_rows,
                dtype=dtype,
                comm=_RankComm(rank),
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
            barrier.abort()

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(tp_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, f"TP worker errors: {errors}"
    return results


# ==============================================================================
# Task A: FREETOKEN_SPEC_MAX_BATCH=auto MoE break-even scaling
# ==============================================================================


def test_spec_max_batch_auto_qwen38_and_qwen4_sm89_keep_c8_enabled(monkeypatch):
    """SPEC_MAX_BATCH=auto must stay >= 16 on sm_89 for Qwen3.8/Qwen4 DFlash2 so C=8 never disables speculation."""
    import freetoken.spec.runner as runner_mod
    from freetoken.spec.adaptive import auto_spec_max_batch, resolve_spec_max_batch
    from freetoken.spec.runner import SpecRunner

    monkeypatch.setenv("FREETOKEN_SPEC_MAX_BATCH", "auto")

    q38_cfg = SimpleNamespace(
        speculative_algorithm="dflash",
        speculative_num_steps=4,
        max_running_req=8,
        moe_strategy="hybrid",
        speculative_max_batch_size=None,
        model_config=SimpleNamespace(num_experts=512, num_experts_per_tok=10),
    )
    q4_cfg = SimpleNamespace(
        speculative_algorithm="dflash",
        speculative_num_steps=5,
        max_running_req=8,
        moe_strategy="auto",
        speculative_max_batch_size=None,
        model_config=SimpleNamespace(num_experts=256, num_experts_per_tok=8),
    )
    dense_cfg = SimpleNamespace(
        speculative_algorithm="dflash",
        speculative_num_steps=4,
        max_running_req=32,
        speculative_max_batch_size=None,
        model_config=SimpleNamespace(num_experts=0),
    )

    cap_q38 = resolve_spec_max_batch(q38_cfg, compute_capability=(8, 9))
    cap_q4 = resolve_spec_max_batch(q4_cfg, compute_capability=(8, 9))
    assert cap_q38 == 24
    assert cap_q4 == 16
    assert resolve_spec_max_batch(dense_cfg, compute_capability=(8, 9)) is None

    # Scaling with hardware (Ampere < Ada < Hopper/Blackwell).
    assert auto_spec_max_batch(q4_cfg, compute_capability=(8, 0)) < cap_q4
    assert auto_spec_max_batch(q4_cfg, compute_capability=(9, 0)) > cap_q4

    # Scaling with spec_steps: larger block_size reduces batch cap monotonically.
    q38_k7 = SimpleNamespace(**{**q38_cfg.__dict__, "speculative_num_steps": 7})
    q38_k15 = SimpleNamespace(**{**q38_cfg.__dict__, "speculative_num_steps": 15})
    assert auto_spec_max_batch(q38_k7, compute_capability=(8, 9)) < cap_q38
    assert auto_spec_max_batch(
        q38_k15, compute_capability=(8, 9)
    ) < auto_spec_max_batch(q38_k7, compute_capability=(8, 9))

    # Sequential drafter (MTP) gets a lower verify-token budget than parallel DFlash2.
    q4_mtp = SimpleNamespace(
        **{
            **q4_cfg.__dict__,
            "speculative_algorithm": "mtp",
            "speculative_num_steps": 5,
        }
    )
    assert auto_spec_max_batch(q4_mtp, compute_capability=(8, 9)) < cap_q4

    # Pure-CPU MoE reduces cap; hybrid/auto stay full.
    q38_cpu = SimpleNamespace(**{**q38_cfg.__dict__, "moe_strategy": "cpu"})
    assert auto_spec_max_batch(q38_cpu, compute_capability=(8, 9)) < cap_q38

    # End-to-end SpecRunner.adjust_config at max_running_req=8 leaves gate=None (no wasted narrow graphs, C=8 drafts!).
    stub_cls = SimpleNamespace(
        adjust_config=lambda c, o: None,
        num_steps=lambda c: (4, 4),
        one_row_verify=True,
        __name__="DFlashProposer",
    )
    monkeypatch.setattr(runner_mod, "proposer_class", lambda c: stub_cls)
    SpecRunner.adjust_config(q38_cfg, lambda k, v: setattr(q38_cfg, k, v))
    assert q38_cfg.speculative_max_batch_size is None

    # At max_running_req=64, SpecRunner.adjust_config engages the break-even gate cleanly.
    q38_hi = SimpleNamespace(
        **{
            **q38_cfg.__dict__,
            "max_running_req": 64,
            "speculative_max_batch_size": None,
        }
    )
    SpecRunner.adjust_config(q38_hi, lambda k, v: setattr(q38_hi, k, v))
    assert q38_hi.speculative_max_batch_size is not None
    assert 16 <= q38_hi.speculative_max_batch_size < 64

    # Explicit integer and off overrides still work verbatim.
    monkeypatch.setenv("FREETOKEN_SPEC_MAX_BATCH", "6")
    assert resolve_spec_max_batch(q38_cfg, compute_capability=(8, 9)) == 6
    monkeypatch.setenv("FREETOKEN_SPEC_MAX_BATCH", "0")
    assert resolve_spec_max_batch(q38_cfg, compute_capability=(8, 9)) is None


# ==============================================================================
# Task B.1: vocab_q4 TP=2 balanced static sharding + batched note_tokens + Triton sm_89
# ==============================================================================


def test_plan_balanced_tp_vocab_qwen38_and_tp4():
    """Static BPE-prefix vocab must split 50/50 across TP=2 (53,248/rank instead of 106,240 vs 256)."""
    from freetoken.models.dflash.draft_head import (
        load_static_vocab_ids,
        plan_balanced_tp_vocab,
    )

    vocab_size = 248320
    static_ids = load_static_vocab_ids(vocab_size, target_size=106496)
    assert len(static_ids) == 106496

    _keep, surplus, recv, assigned = plan_balanced_tp_vocab(
        static_ids, tp_size=2, shard_size=vocab_size // 2
    )
    assert len(assigned[0]) == 53248
    assert len(assigned[1]) == 53248
    assert len(surplus[0]) == 106240 - 53248
    assert len(surplus[1]) == 0
    assert len(recv[1]) == len(surplus[0])
    merged = sorted(assigned[0] + assigned[1])
    assert merged == static_ids

    # TP=4 balance check as well.
    _, _, _, assigned4 = plan_balanced_tp_vocab(
        static_ids, tp_size=4, shard_size=vocab_size // 4
    )
    assert [len(a) for a in assigned4] == [26624, 26624, 26624, 26624]
    assert sorted(t for a in assigned4 for t in a) == static_ids


def test_vocab_q4_tp2_rebalanced_exact_topk_and_no_dup_context(tmp_path):
    """TP=2 rebalanced vocab_q4 splits base rows evenly, preserves exact top-K, and tracks unlisted tokens locally."""
    import struct

    from freetoken.layers.embedding import ParallelLMHead
    from freetoken.models.dflash.draft_head import DEFAULT_CTX_ROWS

    assert DEFAULT_CTX_ROWS >= 2048

    torch.manual_seed(41)
    vocab, hidden = 256, 64
    full_w = torch.randn(vocab, hidden, dtype=torch.bfloat16)
    x = torch.randn(4, hidden, dtype=torch.bfloat16)
    # Put a strong static token on rank 0's tail (tid=100, rebalanced onto rank 1!)
    # and a strong unlisted token on rank 1 (tid=200).
    full_w[100] = x[0] * 4.0
    full_w[200] = x[1] * 4.0

    static_ids = list(range(108)) + list(range(248, 256))  # 108 on rank 0, 8 on rank 1
    bin_path = tmp_path / "vocab.bin"
    bin_path.write_bytes(struct.pack(f"<{len(static_ids)}i", *static_ids))

    h0 = ParallelLMHead(vocab, hidden, tp_size=2, tp_rank=0)
    h1 = ParallelLMHead(vocab, hidden, tp_size=2, tp_rank=1)
    h0.weight = full_w[:128].clone()
    h1.weight = full_w[128:].clone()

    dh0, dh1 = _run_two_phase_tp_rebalance(
        [h0, h1],
        mode="vocab_q4",
        vocab_path=str(bin_path),
        ctx_rows=16,
        dtype=torch.bfloat16,
    )
    assert dh0 is not None and dh1 is not None
    # Perfectly balanced 58 + 58 instead of 108 + 8!
    assert dh0.n_base == 58 and dh1.n_base == 58
    all_base = sorted(dh0.base_global_ids.tolist() + dh1.base_global_ids.tolist())
    assert all_base == static_ids
    # Token 100 was redistributed from rank 0 onto rank 1.
    assert 100 in dh1.base_global_ids.tolist()
    assert 100 not in dh0.base_global_ids.tolist()

    # Dynamic vocab map on rank 0 MUST NOT re-stage token 100 (already covered by rank 1 static base!).
    assert dh0.note_tokens([100]) == 0
    assert dh1.note_tokens([100]) == 0

    # Merged top-K across ranks recovers token 100 as global top-1 for x[0].
    v0, i0 = dh0.local_top_k(x, k=4)
    v1, i1 = dh1.local_top_k(x, k=4)
    merged_v = torch.cat([v0, v1], dim=-1)
    merged_i = torch.cat([i0, i1], dim=-1)
    best_x0 = int(merged_i[0, int(merged_v[0].argmax())])
    assert best_x0 == 100

    # Unlisted token 200 (in rank 1's shard) is absent before note_tokens, wins top-1 for x[1] after.
    assert 200 not in merged_i[1].tolist()
    assert dh0.note_tokens([200]) == 0
    assert dh1.note_tokens([200]) == 1
    v0b, i0b = dh0.local_top_k(x, k=4)
    v1b, i1b = dh1.local_top_k(x, k=4)
    merged_vb = torch.cat([v0b, v1b], dim=-1)
    merged_ib = torch.cat([i0b, i1b], dim=-1)
    assert int(merged_ib[1, int(merged_vb[1].argmax())]) == 200


def test_stage_draft_head_context_batches_all_reqs_in_one_call():
    """DFlashProposer._stage_draft_head_context should call draft_head.note_tokens ONCE per step."""
    from freetoken.spec.dflash.proposer import DFlashProposer

    calls: list[list[int]] = []

    class _FakeDraftHead:
        vocab_map = object()

        def note_tokens(self, ids):
            calls.append(list(ids))
            return len(calls[-1])

    proposer = DFlashProposer.__new__(DFlashProposer)
    proposer.draft = SimpleNamespace(_draft_head=_FakeDraftHead())
    proposer.block = 5

    reqs = [
        SimpleNamespace(
            input_ids=torch.arange(i * 20, i * 20 + 20, dtype=torch.int32),
            cached_len=15,
            device_len=20,
        )
        for i in range(8)
    ]
    proposer._stage_draft_head_context(reqs, is_prefill=False)
    assert len(calls) == 1
    assert len(calls[0]) == 8 * 7  # block + 2 = 7 tokens per req, batched into 1 call

    calls.clear()
    proposer._stage_draft_head_context(reqs, is_prefill=True)
    assert len(calls) == 1
    assert len(calls[0]) == 8 * 5


# ==============================================================================
# Task B.2: SUFFIX_DRAFT eager local codec + O(delta) sync + GUMBEL_VERIFY graph/Triton
# ==============================================================================


def test_suffix_manager_eager_local_preload_and_odelta_tensor_sync(
    tmp_path, monkeypatch
):
    """SuffixDraftManager preloads local codec at __init__ and slices only O(delta) new tokens per step."""
    import freetoken.spec.suffix as suffix_mod
    from freetoken.spec.suffix import ShadowCodec, SuffixDraftManager

    load_calls: list[str] = []

    def fake_build_codec(path: str) -> ShadowCodec:
        load_calls.append(path)
        return ShadowCodec(
            piece=lambda tid: f"t{tid}",
            decode=lambda ids: " ".join(str(i) for i in ids),
            encode=lambda s: [1, 2],
        )

    monkeypatch.setattr(suffix_mod, "build_hf_shadow_codec", fake_build_codec)

    # Local existing model directory -> preloaded once in __init__, NOT on first request!
    mgr = SuffixDraftManager(
        enabled=True,
        enable_shadow=True,
        model_path=str(tmp_path),
    )
    assert load_calls == [str(tmp_path)]

    # Non-existent path does NOT trigger eager preload at __init__.
    load_calls.clear()
    mgr_missing = SuffixDraftManager(
        enabled=True,
        enable_shadow=True,
        model_path=str(tmp_path / "does_not_exist"),
    )
    assert load_calls == []
    assert mgr_missing.enabled is True

    # Spy tensor verifying O(delta) slicing instead of O(N) ids[:hi].tolist() on every decode step.
    class _SliceSpyTensor:
        def __init__(self, data: torch.Tensor) -> None:
            self._data = data
            self.slice_lens: list[int] = []

        def numel(self) -> int:
            return self._data.numel()

        def __getitem__(self, sl):
            sub = self._data[sl]
            self.slice_lens.append(int(sub.numel()))
            return sub

    base_seq = list(range(100, 500)) + [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    full_buf = torch.tensor(base_seq + [10, 11, 12, 13, 14, 15], dtype=torch.int32)
    spy = _SliceSpyTensor(full_buf)
    req = SimpleNamespace(
        uid=7,
        input_ids=spy,
        prompt_len=len(base_seq),
        device_len=len(base_seq),
        cached_len=len(base_seq) - 1,
    )
    mgr.on_prefill([req])
    assert spy.slice_lens == [len(base_seq)]
    assert len(load_calls) == 0  # already preloaded at __init__!

    # Advance 6 decode tokens: must slice ONLY the 6 new tokens, NOT all 416 tokens!
    spy.slice_lens.clear()
    req.cached_len = len(base_seq) + 5
    bypass, _ = mgr.try_propose_batch([req], k=4)
    assert spy.slice_lens == [6]
    assert bypass == [[16, 17, 18, 19]]


def test_gumbel_in_graph_skips_redundant_post_select_and_double_allreduce(monkeypatch):
    """When Gumbel is captured inside the draft CUDA graph, non-grammar batches skip post-select & 2nd all_reduce."""
    from freetoken.spec.dflash.proposer import DFlashProposer

    monkeypatch.setenv("FREETOKEN_GUMBEL_VERIFY", "1")
    post_select_calls = 0
    graph_replays = 0

    class _FakeGraph:
        def replay(self) -> None:
            nonlocal graph_replays
            graph_replays += 1

    proposer = DFlashProposer.__new__(DFlashProposer)
    proposer.device = torch.device("cpu")
    proposer.dtype = torch.float32
    proposer.k = 4
    proposer.block = 5
    proposer.ctx = SimpleNamespace(stream=None, dummy_req=SimpleNamespace(table_idx=0))
    proposer._tp_info = SimpleNamespace(size=2, is_primary=lambda: True)
    proposer.draft = SimpleNamespace(_draft_head=None)
    proposer.window = None
    proposer.dflash_ring = None
    proposer._ring_written_hi = None
    proposer._early_commit_inflight = False
    proposer._gumbel_seeds_ref = {42: 987654321}
    proposer._gumbel_in_graph = True
    proposer._gumbel_graph_in = (
        torch.zeros(2, dtype=torch.int64),
        torch.zeros(2, dtype=torch.bool),
    )
    proposer._graphs = {2: _FakeGraph()}
    proposer._in = (
        torch.zeros(2, dtype=torch.int64),
        torch.zeros(2, dtype=torch.int64),
        torch.zeros(2, dtype=torch.int64),
        torch.ones(2, dtype=torch.float32),
        torch.ones(2, dtype=torch.bool),
        torch.zeros(2, 4, dtype=torch.float32),
    )
    proposer._out = (
        torch.tensor([[11, 12, 13, 14], [0, 0, 0, 0]], dtype=torch.int64),
        torch.zeros(2, 4, 8, dtype=torch.int64),
        torch.full((2, 4, 8), 0.125, dtype=torch.float32),
    )
    proposer._graph_grammar_bufs = (
        torch.zeros(2, 4, 16, dtype=torch.float32),
        torch.zeros(2, 4, 8, dtype=torch.float32),
    )

    def _spy_select(*args, **kwargs):
        nonlocal post_select_calls
        post_select_calls += 1
        return proposer._out[0][:1], proposer._out[1][:1], proposer._out[2][:1]

    proposer._select_and_sync = _spy_select

    req = SimpleNamespace(
        uid=42,
        cached_len=10,
        table_idx=1,
        max_device_len=64,
        output_len=50,
        sampling_params=SamplingParams(temperature=0.8),
        grammar_matcher=None,
    )
    prop = proposer.propose(
        [req],
        rows=torch.tensor([1], dtype=torch.int64),
        pending=torch.tensor([7], dtype=torch.int64),
    )
    assert graph_replays == 1
    assert post_select_calls == 0
    assert int(proposer._gumbel_graph_in[0][0]) == 987654321
    assert bool(proposer._gumbel_graph_in[1][0]) is True
    assert bool(proposer._gumbel_graph_in[1][1]) is False  # padded row masked off
    assert prop.draft_token_ids[0].tolist() == [11, 12, 13, 14]


def test_triton_sm89_offline_compile_gumbel_and_w4a16_kernels():
    """Offline Triton 3.8.0 sm_89 PTX compile check for new/tuned Gumbel and W4A16 kernels."""
    triton = pytest.importorskip("triton")
    from freetoken.kernel.triton.dflash import _selector_gumbel_kernel
    from freetoken.models.dflash.draft_head import _w4a16_g32_gemm_kernel
    from freetoken.spec.gumbel import (
        _gumbel_argmax_dense_kernel,
        _gumbel_argmax_support_kernel,
    )
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import ASTSource

    target = GPUTarget("cuda", 89, 32)

    # 0) _gumbel_argmax_dense_kernel (verify zero fp64 promotion on sm_89!)
    src_dense = ASTSource(
        fn=_gumbel_argmax_dense_kernel,
        signature={
            "probs_ptr": "*fp32",
            "seeds_ptr": "*i64",
            "pos_ptr": "*i64",
            "out_ptr": "*i64",
            "vocab_size": "i32",
            "probs_row_stride": "i32",
        },
        constexprs={"BLOCK_V": 1024},
    )
    compiled_dense = triton.compile(src_dense, target=target, options={"num_warps": 4})
    ptx_dense = compiled_dense.asm.get("ptx", "")
    assert ptx_dense and ".f64" not in ptx_dense and ".local" not in ptx_dense

    # 1) _gumbel_argmax_support_kernel (1-launch Triton sparse Gumbel-Max, zero fp64)
    for block_k, warps in [(16, 1), (32, 1), (64, 1)]:
        src = ASTSource(
            fn=_gumbel_argmax_support_kernel,
            signature={
                "probs_ptr": "*fp32",
                "ids_ptr": "*i64",
                "seeds_ptr": "*i64",
                "pos_ptr": "*i64",
                "out_ptr": "*i64",
                "K": "i32",
                "probs_row_stride": "i32",
                "ids_row_stride": "i32",
            },
            constexprs={"BLOCK_K": block_k},
        )
        compiled = triton.compile(src, target=target, options={"num_warps": warps})
        ptx = compiled.asm.get("ptx", "")
        assert ptx, f"missing PTX for block_k={block_k}"
        assert ".f64" not in ptx, f"unexpected fp64 promotion in block_k={block_k}"
        assert ".local" not in ptx, f"register spill in block_k={block_k}"

    # 2) _selector_gumbel_kernel (1-launch CUDA-graph-safe DFlash2 lattice walk + Philox Gumbel)
    for slots in (4, 5):
        src_sel = ASTSource(
            fn=_selector_gumbel_kernel,
            signature={
                "ids_ptr": "*i64",
                "unary_ptr": "*fp32",
                "state_ptr": "*bf16",
                "anchor_ptr": "*i64",
                "pre_ptr": "*bf16",
                "suc_ptr": "*bf16",
                "temp_ptr": "*fp32",
                "greedy_ptr": "*i1",
                "u_ptr": "*fp32",
                "starts_ptr": "*i64",
                "gumbel_seeds_ptr": "*i64",
                "gumbel_mask_ptr": "*i1",
                "tok_ptr": "*i64",
                "q_ptr": "*fp32",
            },
            constexprs={"SLOTS": slots, "TOP_K": 16, "RANK": 64},
        )
        compiled_sel = triton.compile(src_sel, target=target, options={"num_warps": 4})
        ptx_sel = compiled_sel.asm.get("ptx", "")
        assert ptx_sel, f"missing PTX for slots={slots}"
        assert ".f64" not in ptx_sel, f"unexpected fp64 promotion in slots={slots}"
        assert ".local" not in ptx_sel, f"register spill in slots={slots}"

    # 3) _w4a16_g32_gemm_kernel tuned tile configs including C=8 (M=32 -> BLOCK_M=32, BLOCK_N=128)
    for bm, bn, warps in [(16, 64, 4), (32, 128, 4), (64, 128, 8)]:
        src_w4 = ASTSource(
            fn=_w4a16_g32_gemm_kernel,
            signature={
                "x_ptr": "*bf16",
                "qw_ptr": "*u8",
                "sc_ptr": "*fp16",
                "y_ptr": "*bf16",
                "M": "i32",
                "N": "i32",
                "K": "i32",
                "stride_xm": "i32",
                "stride_xk": "i32",
                "stride_wn": "i32",
                "stride_wk": "i32",
                "stride_sn": "i32",
                "stride_sg": "i32",
                "stride_ym": "i32",
                "stride_yn": "i32",
            },
            constexprs={
                "GROUP_SIZE": 32,
                "BLOCK_M": bm,
                "BLOCK_N": bn,
                "BLOCK_K": 64,
            },
        )
        compiled_w4 = triton.compile(
            src_w4, target=target, options={"num_warps": warps, "num_stages": 3}
        )
        ptx_w4 = compiled_w4.asm.get("ptx", "")
        assert ptx_w4 and ".local" not in ptx_w4, (
            f"missing PTX or spill for w4 bm={bm} bn={bn}"
        )


# ==============================================================================
# Task C: LinearVerifyScratch hygiene & safe default toggles
# ==============================================================================


def test_linear_verify_scratch_ctrl_zeroes_nonpositive_count_and_matches_defaults(
    monkeypatch,
):
    """LinearVerifyScratch clears stale ctrl_master entries on c_i <= 0 and env.py enforces promoted defaults."""
    from freetoken.env import ENV
    from freetoken.kernel.fla.utils import fla_autotune_sm89_enabled
    from freetoken.kvcache.linear_state_pool import LinearVerifyScratch
    from freetoken.models.dflash.draft_head import (
        DFlashCompressedDraftHead,
        draft_head_mode,
    )
    from freetoken.spec.gumbel import gumbel_verify_enabled
    from freetoken.spec.suffix import suffix_draft_enabled

    for name in (
        "FREETOKEN_PLE_FUSED",
        "FREETOKEN_NVFP4_SM89_F16ACC",
        "FREETOKEN_FLA_AUTOTUNE_SM89",
        "FREETOKEN_SPEC_MAX_BATCH",
        "FREETOKEN_DFLASH_DRAFT_HEAD",
        "FREETOKEN_GUMBEL_VERIFY",
        "FREETOKEN_SUFFIX_DRAFT",
    ):
        monkeypatch.delenv(name, raising=False)

    # Opt-in toggles stay strictly OFF by default.
    assert ENV.PLE_FUSED.default_value is False
    assert ENV.NVFP4_SM89_F16ACC.default_value is False

    # 5 promoted zero-trade-off Phase 1 winners default ON.
    assert ENV.FLA_AUTOTUNE_SM89.default_value is True
    assert ENV.SPEC_MAX_BATCH.default_value == "auto"
    assert ENV.DFLASH_DRAFT_HEAD.default_value == "vocab_q4"
    assert ENV.GUMBEL_VERIFY.default_value is True
    assert ENV.SUFFIX_DRAFT.default_value is True

    assert fla_autotune_sm89_enabled() is True
    assert draft_head_mode() == "vocab_q4"
    assert gumbel_verify_enabled() is True
    assert suffix_draft_enabled() is True

    # Under default vocab_q4, tiny non-32-divisible or MXFP8/block-FP8 lm_heads skip gracefully.
    tiny_head = SimpleNamespace(embedding_dim=12, bias=None, vocab_range=(0, 32))
    assert DFlashCompressedDraftHead.build_from_lm_head(tiny_head) is None
    mxfp8_head = SimpleNamespace(
        embedding_dim=64,
        bias=None,
        vocab_range=(0, 32),
        weight=torch.zeros(32, 64, dtype=torch.float8_e4m3fn),
        weight_scale=torch.ones(32, 2, dtype=torch.uint8),
    )
    assert DFlashCompressedDraftHead.build_from_lm_head(mxfp8_head) is None
    block_fp8_head = SimpleNamespace(
        embedding_dim=64,
        bias=None,
        vocab_range=(0, 32),
        weight=torch.zeros(32, 64, dtype=torch.float8_e4m3fn),
        weight_scale=torch.ones(32, 2, dtype=torch.float32),
    )
    assert DFlashCompressedDraftHead.build_from_lm_head(block_fp8_head) is None

    pool = SimpleNamespace(
        recurrent_states=torch.zeros(1, 4, 2, 4, 4, dtype=torch.float32),
        conv_states=torch.zeros(1, 4, 8, 3, dtype=torch.float32),
        _local_k_heads=2,
    )
    scratch = LinearVerifyScratch(pool, max_bs=2, rows_per_req=2)
    scratch.commit(pool, slots=[1], counts=[2])
    assert scratch.has_pending()
    assert scratch._ctrl_master is not None
    assert scratch._ctrl_master[3:6].tolist() == [0, 2, 0]

    # Passing count=0 for slot 1 must clear both _pending and _ctrl_master[3:6].
    scratch.commit(pool, slots=[1], counts=[0])
    assert not scratch.has_pending()
    assert scratch._ctrl_master[3:6].tolist() == [0, 0, 0]
