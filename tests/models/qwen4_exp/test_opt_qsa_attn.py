"""Comprehensive CPU + GPU unit tests for all QSA attention, indexer, and host-KV optimizations.

Covers:
1. P0 #6a: Coalesced K-tile loads + empty-split early exit (FREETOKEN_QSA_COALESCED_K)
2. P0 #6a: <=2048 prefill dense-FA bypass (FREETOKEN_QSA_DENSE_BYPASS)
3. P0 #6b: Exact union-grouped QSA sparse prefill (FREETOKEN_QSA_UNION_PREFILL)
4. P0 #6c: Shared-prefix concurrent QSA indexer (FREETOKEN_QSA_SHARED_PREFIX_INDEX)
           + 1-pass 12-bit histogram top-k (FREETOKEN_QSA_HIST_TOPK)
5. P1 #16a: Opt-in TurboQuant 3.5-bit cold-page host KV compression (FREETOKEN_KV_HOST_TURBOQUANT)
Plus regression pins for fba3c13e exact sm_89 e4m3->f16 dot, WRITE_COUNT, qsa_store_kv_only,
and QSA_SELECTION_STATS.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch
from freetoken.distributed.info import DistributedInfo
from freetoken.env import ENV

from .common import requires_cuda


class _CaptureKernel:
    """Drop-in replacement for a Triton kernel that records grid & kwargs on CPU."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple, tuple, dict]] = []

    def __getitem__(self, grid):
        g = tuple(grid) if isinstance(grid, (tuple, list)) else (grid,)

        def _launch(*args, **kwargs):
            self.calls.append((g, args, kwargs))

        return _launch


# ---------------------------------------------------------------------------
# 0. Env toggles & critical fba3c13e invariants
# ---------------------------------------------------------------------------


def test_env_toggles_defaults_and_invariants():
    assert ENV.QSA_COALESCED_K.value is True
    assert ENV.QSA_DENSE_BYPASS.value == 2048
    assert ENV.QSA_UNION_PREFILL.value is True
    assert ENV.QSA_SHARED_PREFIX_INDEX.value is True
    assert ENV.QSA_HIST_TOPK.value is True
    assert ENV.KV_HOST_TURBOQUANT.value is False
    assert ENV.KV_HOST_TURBOQUANT_BITS.value == 3.5

    # Critical fba3c13e invariant: exact sm_89/sm_90 e4m3->f16 conversion preserved.
    from freetoken.attention.qsa_sparse import (
        QSASelectionSampler,
        QSASparseAttnBackend,
        qsa_selection_stats,
    )
    from freetoken.kernel.triton.qsa import score, topk

    src = inspect.getsource(score._e4m3_exact_fp8_dot_cx.fn)
    assert "cuda_capability_geq(10, 0)" in src
    op_src = score._e4m3_operand.src
    assert "tl.float16" in op_src
    assert hasattr(QSASparseAttnBackend, "qsa_store_kv_only")
    assert callable(qsa_selection_stats) and QSASelectionSampler is not None
    assert topk.SELECT_CHUNK == 8192
    assert topk.qsa_select_scratch_width(10240, 512) > 0


# ---------------------------------------------------------------------------
# 1. P0 #6a: Coalesced K-tile loads + empty-split early exit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kv_fmt_name", ["none", "fp8_per_token_head", "int8_per_token_head", "nvfp4"]
)
@pytest.mark.parametrize("has_gate", [False, True])
@pytest.mark.parametrize("coalesced", [True, False])
def test_coalesced_k_toggle_and_dispatch(monkeypatch, kv_fmt_name, has_gate, coalesced):
    import freetoken.kernel.triton.qsa.attend as attend_mod
    from freetoken.kvcache.format import KV_FORMATS

    split_cap = _CaptureKernel()
    merge_cap = _CaptureKernel()
    monkeypatch.setattr(attend_mod, "_qsa_sparse_paged_gqa_splitk_kernel", split_cap)
    monkeypatch.setattr(attend_mod, "_qsa_merge_splitk_kernel", merge_cap)
    monkeypatch.setattr(ENV.QSA_COALESCED_K, "value", coalesced)

    fmt = KV_FORMATS[kv_fmt_name]
    pages, ps, kv_heads, q_heads, dim, rows, topk = 8, 64, 1, 12, 256, 4, 2051
    q = torch.zeros((rows, q_heads, dim), dtype=torch.bfloat16)
    k_cache = torch.zeros(
        (pages, ps, kv_heads, fmt.elem_dim(dim)),
        dtype=fmt.elem_tensor_dtype(torch.bfloat16),
    )
    v_cache = torch.zeros_like(k_cache)
    k_scale = (
        torch.ones(
            (pages * ps, kv_heads, fmt.scale_dim(dim)), dtype=fmt.scale_store_dtype
        )
        if fmt.quantized
        else None
    )
    v_scale = torch.ones_like(k_scale) if k_scale is not None else None
    indices = torch.full((rows, topk), -1, dtype=torch.int32)
    block_table = torch.zeros((2, 4), dtype=torch.int32)
    t2r = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
    positions = torch.tensor([10, 11, 200, 201], dtype=torch.int32)
    gate = torch.zeros_like(q) if has_gate else None

    attend_mod.qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        indices,
        block_table,
        t2r,
        kv_format=fmt,
        k_scale=k_scale,
        v_scale=v_scale,
        output_gate=gate,
        positions=positions,
    )
    assert len(split_cap.calls) == 1
    grid, _args, kw = split_cap.calls[0]
    assert grid[0] == rows and grid[1] == kv_heads and grid[2] >= 1
    assert kw["COALESCED_K"] is coalesced
    assert kw["HAS_GATE"] is has_gate
    assert kw["BOUNDED"] is True
    assert kw["KV_FMT"] == kv_fmt_name
    if grid[2] > 1:
        assert len(merge_cap.calls) == 1
        assert merge_cap.calls[0][2]["HAS_GATE"] is has_gate


@requires_cuda
@pytest.mark.parametrize("kv_fmt_name", ["none", "fp8_per_token_head", "nvfp4"])
@pytest.mark.parametrize("has_gate", [False, True])
def test_coalesced_k_gpu_matches_strided(kv_fmt_name, has_gate):
    from freetoken.kernel.triton.kv_rows import store_kv_rows
    from freetoken.kernel.triton.qsa import qsa_sparse_paged_attention
    from freetoken.kvcache.format import KV_FORMATS

    device = torch.device("cuda")
    torch.manual_seed(42)
    fmt = KV_FORMATS[kv_fmt_name]
    pages, ps, kv_heads, q_heads, dim = 16, 64, 1, 12, 256
    slots = pages * ps
    k_raw = (
        torch.randn((slots, kv_heads * dim), device=device, dtype=torch.bfloat16) * 0.3
    )
    v_raw = (
        torch.randn((slots, kv_heads * dim), device=device, dtype=torch.bfloat16) * 0.3
    )
    if fmt.quantized:
        k_cache = torch.zeros(
            (slots, kv_heads, fmt.elem_dim(dim)),
            device=device,
            dtype=fmt.elem_store_dtype,
        )
        v_cache = torch.zeros_like(k_cache)
        k_sc = torch.zeros(
            (slots, kv_heads, fmt.scale_dim(dim)),
            device=device,
            dtype=fmt.scale_store_dtype,
        )
        v_sc = torch.zeros_like(k_sc)
        store_kv_rows(
            fmt,
            k_raw,
            v_raw,
            torch.arange(slots, device=device, dtype=torch.int32),
            k_cache,
            v_cache,
            k_sc,
            v_sc,
        )
        k_cache = k_cache.view(pages, ps, kv_heads, -1)
        v_cache = v_cache.view(pages, ps, kv_heads, -1)
    else:
        k_cache = k_raw.view(pages, ps, kv_heads, dim).contiguous()
        v_cache = v_raw.view(pages, ps, kv_heads, dim).contiguous()
        k_sc = v_sc = None

    block_table = torch.randperm(pages, device=device, dtype=torch.int32).view(2, 8)
    # Include short positions (triggering empty splits) and a padded request (-1)
    rows, topk = 5, 256
    t2r = torch.tensor([0, 0, 1, 1, -1], dtype=torch.int32, device=device)
    positions = torch.tensor([3, 40, 120, 255, 0], dtype=torch.int32, device=device)
    indices = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
    for r in range(4):
        n = int(positions[r].item()) + 1
        indices[r, :n] = torch.arange(n, dtype=torch.int32, device=device)
    q = torch.randn((rows, q_heads, dim), device=device, dtype=torch.bfloat16)
    gate = torch.randn_like(q) if has_gate else None

    out_new = qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        indices,
        block_table,
        t2r,
        kv_format=fmt,
        k_scale=k_sc,
        v_scale=v_sc,
        output_gate=gate,
        positions=positions,
        coalesced_k=True,
    )
    out_old = qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        indices,
        block_table,
        t2r,
        kv_format=fmt,
        k_scale=k_sc,
        v_scale=v_sc,
        output_gate=gate,
        positions=positions,
        coalesced_k=False,
    )
    torch.testing.assert_close(out_new, out_old, rtol=1e-4, atol=1e-4)
    assert torch.count_nonzero(out_new[4]) == 0


# ---------------------------------------------------------------------------
# 2. P0 #6a: <=2048 Prefill Dense-FA Bypass
# ---------------------------------------------------------------------------


def _fake_qsa_backend(
    monkeypatch, *, token_topk=2048, ratio=4, kv_format_name="fp8_per_token_head"
):
    import freetoken.attention.qsa_sparse as qsa
    from freetoken.kvcache.format import KV_FORMATS

    monkeypatch.setattr(qsa, "_CPU_PINNED", {"device": "cpu", "dtype": torch.int32})
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self, *a, **k: self)
    monkeypatch.setattr(
        qsa,
        "get_global_ctx",
        lambda: SimpleNamespace(page_table=torch.zeros(4, 4096, dtype=torch.int32)),
    )
    fmt = KV_FORMATS[kv_format_name]
    backend = object.__new__(qsa.QSASparseAttnBackend)
    backend.device = torch.device("cpu")
    backend.dtype = torch.bfloat16
    backend.page_size = 64
    backend.ratio = ratio
    backend.cmp_page_size = 64 // ratio
    backend.token_topk = token_topk
    backend.block_topk = token_topk // ratio
    backend.select_width = token_topk + ratio - 1
    backend._indices_width = backend.select_width
    backend.head_dim = 256
    backend.index_heads = 4
    backend.index_head_dim = 128
    backend._idx_slot = {3: 0, 7: 1}
    backend._fi_attend = None
    backend._block_topk_kernel = None
    backend._graph = {}
    backend.eager_select_scratch = None
    k_buf = torch.zeros(
        (8, 64, 1, fmt.elem_dim(256)), dtype=fmt.elem_tensor_dtype(torch.bfloat16)
    )
    v_buf = torch.zeros_like(k_buf)
    sc = (
        torch.ones((8 * 64, 1, fmt.scale_dim(256)), dtype=fmt.scale_store_dtype)
        if fmt.quantized
        else None
    )
    backend.kvcache = SimpleNamespace(
        kv_format=fmt,
        k_cache=lambda _lid: k_buf,
        v_cache=lambda _lid: v_buf,
        k_scale=lambda _lid: sc,
        v_scale=lambda _lid: sc,
        cmp_k_cache=lambda _slot: torch.zeros((8 * 16 + 4, 128), dtype=torch.uint8),
        cmp_scratch_base=8 * 16,
    )
    return backend


def test_dense_bypass_eligibility_and_select_skip(monkeypatch):
    backend = _fake_qsa_backend(monkeypatch)
    select_calls = {"n": 0}

    def _boom(_self, _qi, _md, _slot):
        select_calls["n"] += 1
        return torch.zeros((1, backend.select_width), dtype=torch.int32)

    monkeypatch.setattr(type(backend), "_select", _boom)

    def _make_batch(lengths, phase):
        reqs = [
            SimpleNamespace(extend_len=n, device_len=n, table_idx=i)
            for i, n in enumerate(lengths)
        ]
        b = SimpleNamespace(
            phase=phase,
            reqs=reqs,
            padded_reqs=reqs,
            positions=torch.cat([torch.arange(n, dtype=torch.int32) for n in lengths]),
        )
        backend.prepare_metadata(b)
        b.attn_metadata.positions = b.positions
        b.attn_metadata.q_index = torch.zeros((sum(lengths), 4, 128), dtype=torch.uint8)
        return b

    # Prefill with max_seq_len <= 2048 bypasses _select completely
    b_short = _make_batch([512, 2048], "prefill")
    assert backend.qsa_select(3, b_short) is None
    assert b_short.attn_metadata.use_dense_bypass is True
    assert select_calls["n"] == 0

    # Prefill above threshold uses _select
    b_long = _make_batch([2049], "prefill")
    assert backend.qsa_select(3, b_long) is not None
    assert b_long.attn_metadata.use_dense_bypass is False
    assert select_calls["n"] == 1

    # Decode and verify NEVER use dense bypass
    for phase in ("decode", "verify"):
        b_dec = _make_batch([4], phase)
        assert backend.qsa_select(3, b_dec) is not None
        assert b_dec.attn_metadata.use_dense_bypass is False

    # FREETOKEN_QSA_DENSE_BYPASS=0 disables dense bypass
    monkeypatch.setattr(ENV.QSA_DENSE_BYPASS, "value", 0)
    b_off = _make_batch([256], "prefill")
    assert backend.qsa_select(3, b_off) is not None
    assert b_off.attn_metadata.use_dense_bypass is False

    # Threshold > token_topk + ratio - 1 still clamps to exact QSA budget (KL=0.0 safety!)
    monkeypatch.setattr(ENV.QSA_DENSE_BYPASS, "value", 8192)
    b_cap_ok = _make_batch([2051], "prefill")
    assert backend._should_dense_bypass(b_cap_ok.attn_metadata) is True
    b_cap_over = _make_batch([2052], "prefill")
    assert backend._should_dense_bypass(b_cap_over.attn_metadata) is False


@pytest.mark.parametrize(
    "kv_fmt_name", ["none", "fp8_per_token_head", "int8_per_token_head", "nvfp4"]
)
def test_dense_bypass_attend_dispatch_all_kv_formats(monkeypatch, kv_fmt_name):
    import freetoken.kernel.triton.qsa.attend as attend_mod

    cap = _CaptureKernel()
    monkeypatch.setattr(attend_mod, "_qsa_dense_paged_gqa_kernel", cap)
    backend = _fake_qsa_backend(monkeypatch, kv_format_name=kv_fmt_name)

    reqs = [
        SimpleNamespace(extend_len=128, device_len=256, table_idx=0),
        SimpleNamespace(extend_len=64, device_len=64, table_idx=1),
    ]
    batch = SimpleNamespace(
        phase="prefill",
        reqs=reqs,
        padded_reqs=reqs,
        positions=torch.cat(
            [
                torch.arange(128, 256, dtype=torch.int32),
                torch.arange(64, dtype=torch.int32),
            ]
        ),
    )
    backend.prepare_metadata(batch)
    batch.attn_metadata.positions = batch.positions
    batch.attn_metadata.use_dense_bypass = True

    q = torch.zeros((192, 12, 256), dtype=torch.bfloat16)
    gate = torch.zeros_like(q)
    out = backend.qsa_attend(q, None, 3, batch, output_gate=gate)
    assert out.shape == q.shape
    assert len(cap.calls) == 1
    grid, _args, kw = cap.calls[0]
    assert grid[0] == 2 and grid[1] == 12
    assert kw["HAS_GATE"] is True
    assert kw["KV_FMT"] == kv_fmt_name
    assert kw["SINGLE_PAGE_TILE"] is True


@requires_cuda
@pytest.mark.parametrize("kv_fmt_name", ["none", "fp8_per_token_head", "nvfp4"])
def test_dense_bypass_gpu_matches_sparse_and_preserves_slab(kv_fmt_name):
    from freetoken.kernel.triton.kv_rows import store_kv_rows
    from freetoken.kernel.triton.qsa import (
        qsa_dense_paged_attention,
        qsa_sparse_paged_attention,
    )
    from freetoken.kvcache.format import KV_FORMATS

    device = torch.device("cuda")
    torch.manual_seed(77)
    fmt = KV_FORMATS[kv_fmt_name]
    pages, ps, kv_heads, q_heads, dim = 24, 64, 1, 12, 256
    slots = pages * ps
    k_raw = (
        torch.randn((slots, kv_heads * dim), device=device, dtype=torch.bfloat16) * 0.3
    )
    v_raw = (
        torch.randn((slots, kv_heads * dim), device=device, dtype=torch.bfloat16) * 0.3
    )
    if fmt.quantized:
        k_cache = torch.zeros(
            (slots, kv_heads, fmt.elem_dim(dim)),
            device=device,
            dtype=fmt.elem_store_dtype,
        )
        v_cache = torch.zeros_like(k_cache)
        k_sc = torch.zeros(
            (slots, kv_heads, fmt.scale_dim(dim)),
            device=device,
            dtype=fmt.scale_store_dtype,
        )
        v_sc = torch.zeros_like(k_sc)
        store_kv_rows(
            fmt,
            k_raw,
            v_raw,
            torch.arange(slots, device=device, dtype=torch.int32),
            k_cache,
            v_cache,
            k_sc,
            v_sc,
        )
        k_cache = k_cache.view(pages, ps, kv_heads, -1)
        v_cache = v_cache.view(pages, ps, kv_heads, -1)
    else:
        k_cache = k_raw.view(pages, ps, kv_heads, dim).contiguous()
        v_cache = v_raw.view(pages, ps, kv_heads, dim).contiguous()
        k_sc = v_sc = None

    # Ragged extend prefill: req 0 has cached prefix 100 + extend 200; req 1 cold 150
    block_table = torch.randperm(pages, device=device, dtype=torch.int32)[:12].view(
        2, 6
    )
    cu_seqlens = torch.tensor([0, 200, 350], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([300, 150], dtype=torch.int32, device=device)
    positions = torch.cat(
        [
            torch.arange(100, 300, dtype=torch.int32, device=device),
            torch.arange(0, 150, dtype=torch.int32, device=device),
        ]
    )
    t2r = torch.cat(
        [
            torch.zeros(200, dtype=torch.int32, device=device),
            torch.ones(150, dtype=torch.int32, device=device),
        ]
    )
    indices = torch.full((350, 300), -1, dtype=torch.int32, device=device)
    for r in range(350):
        n = int(positions[r].item()) + 1
        indices[r, :n] = torch.arange(n, dtype=torch.int32, device=device)
    q = torch.randn((350, q_heads, dim), device=device, dtype=torch.bfloat16)
    gate = torch.randn_like(q)

    got = qsa_dense_paged_attention(
        q,
        k_cache,
        v_cache,
        block_table,
        cu_seqlens,
        seq_lens,
        positions,
        200,
        kv_format=fmt,
        k_scale=k_sc,
        v_scale=v_sc,
        output_gate=gate,
    )
    ref = qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        indices,
        block_table,
        t2r,
        kv_format=fmt,
        k_scale=k_sc,
        v_scale=v_sc,
        is_prefill=True,
        output_gate=gate,
        positions=positions,
    )
    torch.testing.assert_close(got.float(), ref.float(), rtol=2e-2, atol=2e-2)


# ---------------------------------------------------------------------------
# 3. P0 #6b: Exact Union-Grouped QSA Prefill
# ---------------------------------------------------------------------------


def test_union_group_shape_eligibility_and_ragged_map(monkeypatch):
    from freetoken.kernel.triton.qsa import (
        qsa_union_eligible,
        qsa_union_group_map,
        union_group_shape,
    )

    # Qwen4-35B-A3B TP=2 (group_size=8) -> G=8, BM=64, h_blocks=1
    assert union_group_shape(8) == (8, 8, 1, 64)
    # Qwen3.8-Flash-Next TP=2 (group_size=12) -> G=5, BM=64, h_blocks=1
    assert union_group_shape(12) == (5, 12, 1, 64)
    # TP=1 wide GQA (group_size=24) -> G=8, head_tile=8, h_blocks=3, BM=64
    assert union_group_shape(24) == (8, 8, 3, 64)
    # Toy test geometry (group_size=2) -> G=8, BM=16
    assert union_group_shape(2) == (8, 2, 1, 16)

    assert qsa_union_eligible(256, 12, 1, 256, 4, 64) is True
    assert (
        qsa_union_eligible(32, 12, 1, 256, 4, 64) is False
    )  # below QSA_UNION_MIN_ROWS
    monkeypatch.setattr(ENV.QSA_UNION_PREFILL, "value", False)
    assert qsa_union_eligible(256, 12, 1, 256, 4, 64) is False
    monkeypatch.setattr(ENV.QSA_UNION_PREFILL, "value", True)

    # Ragged multi-request group map never crosses request boundaries
    qo_indptr = torch.tensor([0, 11, 11, 18], dtype=torch.int32)
    kv_len = torch.tensor([21, 0, 17], dtype=torch.int32)
    row0, nrows, reqs, nbs, max_nb = qsa_union_group_map(
        qo_indptr, kv_len, group_rows=5, compress_ratio=4, device=torch.device("cpu")
    )
    assert row0.tolist() == [0, 5, 10, 11, 16]
    assert nrows.tolist() == [5, 5, 1, 5, 2]
    assert reqs.tolist() == [0, 0, 0, 2, 2]
    assert nbs.tolist() == [6, 6, 6, 5, 5]
    assert max_nb == 6


@pytest.mark.parametrize("kv_fmt_name", ["none", "fp8_per_token_head", "nvfp4"])
def test_union_prefill_dispatch_and_bitmap_chunking(monkeypatch, kv_fmt_name):
    import freetoken.kernel.triton.qsa.union_attend as umod
    from freetoken.kvcache.format import KV_FORMATS

    sc_cap, cm_cap, at_cap = _CaptureKernel(), _CaptureKernel(), _CaptureKernel()
    monkeypatch.setattr(umod, "_qsa_union_scatter_kernel", sc_cap)
    monkeypatch.setattr(umod, "_qsa_union_compact_kernel", cm_cap)
    monkeypatch.setattr(umod, "_qsa_union_attn_kernel", at_cap)
    # Force bitmap chunking into multiple chunks to verify ultra-long context chunking path
    monkeypatch.setattr(umod, "_QSA_UNION_MAX_BM_BYTES", 2048)

    fmt = KV_FORMATS[kv_fmt_name]
    rows, q_heads, kv_heads, dim, ps = 80, 12, 1, 256, 64
    pages = 32
    q = torch.zeros((rows, q_heads, dim), dtype=torch.bfloat16)
    k_cache = torch.zeros(
        (pages, ps, kv_heads, fmt.elem_dim(dim)),
        dtype=fmt.elem_tensor_dtype(torch.bfloat16),
    )
    v_cache = torch.zeros_like(k_cache)
    k_sc = (
        torch.ones(
            (pages * ps, kv_heads, fmt.scale_dim(dim)), dtype=fmt.scale_store_dtype
        )
        if fmt.quantized
        else None
    )
    v_sc = torch.ones_like(k_sc) if k_sc is not None else None
    indices = torch.full((rows, 2051), -1, dtype=torch.int32)
    block_table = torch.zeros((1, 16), dtype=torch.int32)
    seq_lens = torch.tensor([1024], dtype=torch.int32)
    positions = torch.arange(rows, dtype=torch.int32)
    gate = torch.zeros_like(q)
    gmap = umod.qsa_union_group_map(
        torch.tensor([0, rows], dtype=torch.int32), seq_lens, 5, 4, torch.device("cpu")
    )

    out = umod.qsa_union_paged_attention(
        q,
        k_cache,
        v_cache,
        indices,
        block_table,
        seq_lens,
        positions,
        gmap,
        compress_ratio=4,
        block_topk=512,
        kv_format=fmt,
        k_scale=k_sc,
        v_scale=v_sc,
        output_gate=gate,
    )
    assert out.shape == q.shape
    # 80 / 5 = 16 groups; nb=256 -> 64 int32 words = 256 B/group -> 2048/256 = 8 groups/chunk -> 2 chunks
    assert len(sc_cap.calls) == 2 and len(cm_cap.calls) == 2 and len(at_cap.calls) == 2
    assert at_cap.calls[0][2]["HAS_GATE"] is True
    assert at_cap.calls[0][2]["SPLIT_D"] is (kv_fmt_name != "nvfp4")
    assert at_cap.calls[0][2]["KV_FMT"] == kv_fmt_name


@requires_cuda
@pytest.mark.parametrize("kv_fmt_name", ["none", "fp8_per_token_head", "nvfp4"])
@pytest.mark.parametrize("q_heads", [8, 12])
def test_union_prefill_gpu_exact_parity(kv_fmt_name, q_heads):
    from freetoken.kernel.triton.kv_rows import store_kv_rows
    from freetoken.kernel.triton.qsa import (
        expand_qsa_block_indices,
        qsa_sparse_paged_attention,
        qsa_union_group_map,
        qsa_union_paged_attention,
        union_group_shape,
    )
    from freetoken.kvcache.format import KV_FORMATS

    device = torch.device("cuda")
    torch.manual_seed(99 + q_heads)
    fmt = KV_FORMATS[kv_fmt_name]
    pages, ps, kv_heads, dim, ratio, token_topk = 64, 64, 1, 256, 4, 256
    block_topk = token_topk // ratio
    slots = pages * ps
    k_raw = (
        torch.randn((slots, kv_heads * dim), device=device, dtype=torch.bfloat16) * 0.3
    )
    v_raw = (
        torch.randn((slots, kv_heads * dim), device=device, dtype=torch.bfloat16) * 0.3
    )
    if fmt.quantized:
        k_cache = torch.zeros(
            (slots, kv_heads, fmt.elem_dim(dim)),
            device=device,
            dtype=fmt.elem_store_dtype,
        )
        v_cache = torch.zeros_like(k_cache)
        k_sc = torch.zeros(
            (slots, kv_heads, fmt.scale_dim(dim)),
            device=device,
            dtype=fmt.scale_store_dtype,
        )
        v_sc = torch.zeros_like(k_sc)
        store_kv_rows(
            fmt,
            k_raw,
            v_raw,
            torch.arange(slots, device=device, dtype=torch.int32),
            k_cache,
            v_cache,
            k_sc,
            v_sc,
        )
        k_cache = k_cache.view(pages, ps, kv_heads, -1)
        v_cache = v_cache.view(pages, ps, kv_heads, -1)
    else:
        k_cache = k_raw.view(pages, ps, kv_heads, dim).contiguous()
        v_cache = v_raw.view(pages, ps, kv_heads, dim).contiguous()
        k_sc = v_sc = None

    # Ragged 2-request prefill: req 0 len=515 (cached 300, extend 215), req 1 len=403 (extend 403)
    block_table = torch.randperm(pages, device=device, dtype=torch.int32)[:20].view(
        2, 10
    )
    seq_lens_cpu = torch.tensor([515, 403], dtype=torch.int32)
    qo_indptr_cpu = torch.tensor([0, 215, 618], dtype=torch.int32)
    seq_lens = seq_lens_cpu.to(device)
    positions = torch.cat(
        [
            torch.arange(300, 515, dtype=torch.int32, device=device),
            torch.arange(0, 403, dtype=torch.int32, device=device),
        ]
    )
    t2r = torch.cat(
        [
            torch.zeros(215, dtype=torch.int32, device=device),
            torch.ones(403, dtype=torch.int32, device=device),
        ]
    )
    rows = 618
    blocks = torch.full((rows, block_topk), -1, dtype=torch.int32, device=device)
    for r in range(rows):
        vis = (int(positions[r].item()) + 1) // ratio
        if vis <= block_topk:
            blocks[r, :vis] = torch.arange(vis, dtype=torch.int32, device=device)
        else:
            # Consecutive rows share ~75% blocks + some unique blocks
            base = (r // 4) % max(1, vis - block_topk)
            chosen = (
                torch.arange(base, base + block_topk, dtype=torch.int32, device=device)
                % vis
            )
            blocks[r] = chosen.sort().values
    indices = torch.empty(
        (rows, token_topk + ratio - 1), dtype=torch.int32, device=device
    )
    expand_qsa_block_indices(
        blocks, positions, seq_lens, t2r, ratio, token_topk, indices
    )

    q = torch.randn((rows, q_heads, dim), device=device, dtype=torch.bfloat16)
    gate = torch.randn_like(q)
    g_rows, _, _, _ = union_group_shape(q_heads // kv_heads)
    gmap = qsa_union_group_map(qo_indptr_cpu, seq_lens_cpu, g_rows, ratio, device)

    got = qsa_union_paged_attention(
        q,
        k_cache,
        v_cache,
        indices,
        block_table,
        seq_lens,
        positions,
        gmap,
        compress_ratio=ratio,
        block_topk=block_topk,
        kv_format=fmt,
        k_scale=k_sc,
        v_scale=v_sc,
        output_gate=gate,
    )
    ref = qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        indices,
        block_table,
        t2r,
        kv_format=fmt,
        k_scale=k_sc,
        v_scale=v_sc,
        is_prefill=True,
        output_gate=gate,
        positions=positions,
    )
    torch.testing.assert_close(got.float(), ref.float(), rtol=2e-2, atol=2e-2)


# ---------------------------------------------------------------------------
# 4A. P0 #6c: Shared-Prefix Concurrent QSA Indexer
# ---------------------------------------------------------------------------


def test_shared_prefix_planner_groups_concurrent_requests():
    from freetoken.kernel.triton.qsa import qsa_plan_shared_prefix

    # 8 decode requests:
    # req 0, 3, 5 share prefix A of 160 pages (req 5 diverges at page 144 -> LCP = 144 pages = 2304 blocks)
    # req 1, 4 share prefix B of 192 pages (3072 blocks)
    # req 2 unique prefix
    # req 6 short prefix (100 pages < 128)
    # req 7 empty padding (seq_len=0)
    bs, table_w, cmp_ps, ratio = 8, 256, 16, 4
    bt = torch.full((bs, table_w), -1, dtype=torch.int32)
    pref_a = torch.arange(1000, 1000 + 200, dtype=torch.int32)
    pref_b = torch.arange(5000, 5000 + 200, dtype=torch.int32)
    bt[0, :180] = pref_a[:180]
    bt[3, :160] = pref_a[:160]
    bt[5, :160] = pref_a[:160]
    bt[5, 144:160] = torch.arange(
        9000, 9000 + 16, dtype=torch.int32
    )  # diverges at page 144
    bt[1, :192] = pref_b[:192]
    bt[4, :200] = pref_b[:200]
    bt[2, :180] = torch.arange(7000, 7180, dtype=torch.int32)
    bt[6, :100] = pref_a[:100]

    seq_lens = torch.tensor(
        [180 * 64, 192 * 64, 180 * 64, 160 * 64, 200 * 64, 160 * 64, 100 * 64, 0],
        dtype=torch.int32,
    )
    positions = (seq_lens - 1).clamp_min(0)

    req_start, leader, cols, rows, nrows = qsa_plan_shared_prefix(
        bt,
        seq_lens,
        positions,
        cmp_ps,
        ratio,
        rows_per_request=1,
        min_shared_pages=128,
        min_scored=512,
    )
    # Group 0: reqs 0, 3, 5 -> 144 pages * 16 = 2304 blocks (exact multiple of 64)
    assert int(leader[0].item()) == 0
    assert int(cols[0].item()) == 144 * 16
    assert int(nrows[0].item()) == 3
    assert rows[0, :3].tolist() == [0, 3, 5]
    # Group 1: reqs 1, 4 -> 192 pages * 16 = 3072 blocks
    assert int(leader[1].item()) == 1
    assert int(cols[1].item()) == 192 * 16
    assert int(nrows[1].item()) == 2
    assert rows[1, :2].tolist() == [1, 4]
    # Remaining group slots inactive
    assert int(nrows[2].item()) == 0 and int(nrows[3].item()) == 0
    # Per-request start columns
    assert req_start.tolist() == [2304, 3072, 0, 2304, 3072, 2304, 0, 0]


def test_shared_prefix_planner_splits_verify_groups_at_group_rows():
    from freetoken.kernel.triton.qsa import qsa_plan_shared_prefix

    # 8 verify requests x 4 rows/req = 32 rows all sharing 160 pages -> 2 groups of 4 reqs (16 rows each)
    bs, table_w, cmp_ps, ratio, rpr = 8, 200, 16, 4, 4
    bt = (
        torch.arange(table_w, dtype=torch.int32)
        .unsqueeze(0)
        .expand(bs, -1)
        .contiguous()
    )
    seq_lens = torch.full((bs,), 160 * 64, dtype=torch.int32)
    positions = torch.cat(
        [torch.arange(160 * 64 - rpr, 160 * 64, dtype=torch.int32) for _ in range(bs)]
    )
    req_start, leader, cols, rows, nrows = qsa_plan_shared_prefix(
        bt,
        seq_lens,
        positions,
        cmp_ps,
        ratio,
        rows_per_request=rpr,
        min_shared_pages=128,
        min_scored=512,
    )
    # Note: min_vis = (160*64 - 4 + 1)//4 = 2559 -> 2559//16 = 159 full pages -> 159*16 = 2544 -> //64*64 = 2496
    expected_cols = ((159 * 16) // 64) * 64
    assert int(nrows[0].item()) == 16 and int(nrows[1].item()) == 16
    assert int(leader[0].item()) == 0 and int(leader[1].item()) == 4
    assert int(cols[0].item()) == expected_cols and int(cols[1].item()) == expected_cols
    assert rows[0].tolist() == list(range(16))
    assert rows[1].tolist() == list(range(16, 32))
    assert req_start.tolist() == [expected_cols] * bs


def test_shared_prefix_backend_wiring_and_toggle(monkeypatch):
    import freetoken.kernel.triton.qsa as qsa_pkg

    backend = _fake_qsa_backend(monkeypatch)
    # Give backend a page table wide enough (>=128 pages = 8192 tokens)
    pages = 160
    backend.kvcache.cmp_k_cache = lambda _slot: torch.zeros(
        (pages * 16 + 4, 128), dtype=torch.uint8
    )
    backend.kvcache.cmp_scratch_base = pages * 16

    plan_calls = []
    shared_calls = []
    paged_calls = []

    def fake_plan(*args, **kwargs):
        plan_calls.append((args, kwargs))
        return (
            torch.tensor([2048, 2048], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([2048], dtype=torch.int32),
            torch.full((1, 16), -1, dtype=torch.int32),
            torch.tensor([2], dtype=torch.int32),
        )

    def fake_shared(*args, **kwargs):
        shared_calls.append((args, kwargs))
        return args[7]

    def fake_paged(*args, **kwargs):
        paged_calls.append((args, kwargs))
        return args[7], args[8]

    monkeypatch.setattr(qsa_pkg, "qsa_plan_shared_prefix", fake_plan)
    monkeypatch.setattr(qsa_pkg, "qsa_mqa_shared_prefix", fake_shared)
    monkeypatch.setattr(qsa_pkg, "qsa_mqa_paged", fake_paged)
    monkeypatch.setattr(qsa_pkg, "expand_qsa_block_indices", lambda *a, **k: a[-1])
    monkeypatch.setattr(backend, "_top_blocks", lambda *a, **k: None)

    from freetoken.attention.qsa_sparse import QSASparseMetadata

    md = QSASparseMetadata(
        is_decode=True,
        last_indices=torch.tensor([0, 1], dtype=torch.int32),
        qo_indptr_cpu=torch.tensor([0, 1, 2], dtype=torch.int32),
        kv_len_cpu=torch.tensor([pages * 64, pages * 64], dtype=torch.int32),
        rows_per_req=1,
        max_extend_len=1,
        token_to_req=torch.tensor([0, 1], dtype=torch.int32),
        cu_seqlens=torch.tensor([0, 1, 2], dtype=torch.int32),
        seq_lens=torch.tensor([pages * 64, pages * 64], dtype=torch.int32),
        ring_slots=torch.tensor([0, 1], dtype=torch.int32),
        block_table=torch.arange(pages, dtype=torch.int32)
        .unsqueeze(0)
        .expand(2, -1)
        .contiguous(),
        positions=torch.tensor([pages * 64 - 1, pages * 64 - 1], dtype=torch.int32),
        is_prefill=False,
    )
    qi = torch.zeros((2, 4, 128), dtype=torch.uint8)
    # Layer 0 builds plan once; layer 1 reuses md.shared_plan!
    backend._select(qi, md, slot=0)
    backend._select(qi, md, slot=1)
    assert len(plan_calls) == 1
    assert len(shared_calls) == 2
    assert len(paged_calls) == 2
    assert paged_calls[0][1]["start_col"] is not None

    # Disabling FREETOKEN_QSA_SHARED_PREFIX_INDEX skips planner & shared kernel completely
    monkeypatch.setattr(ENV.QSA_SHARED_PREFIX_INDEX, "value", False)
    md.shared_plan = None
    backend._select(qi, md, slot=0)
    assert len(plan_calls) == 1
    assert len(shared_calls) == 2
    assert paged_calls[-1][1]["start_col"] is None


@requires_cuda
@pytest.mark.parametrize("index_fp8", [False, True])
@pytest.mark.parametrize("rpr", [1, 4])
def test_shared_prefix_gpu_bit_exact_parity(index_fp8, rpr):
    from freetoken.kernel.triton.qsa import (
        qsa_mqa_paged,
        qsa_mqa_shared_prefix,
        qsa_plan_shared_prefix,
    )

    device = torch.device("cuda")
    torch.manual_seed(123 + rpr)
    bs, pages_shared, pages_tail, cmp_ps, ratio, dim = 4, 140, 20, 16, 4, 128
    table_w = pages_shared + pages_tail
    total_pages = pages_shared + bs * pages_tail
    shared_ids = torch.randperm(pages_shared, device=device, dtype=torch.int32)
    bt = torch.empty((bs, table_w), dtype=torch.int32, device=device)
    for r in range(bs):
        bt[r, :pages_shared] = shared_ids
        bt[r, pages_shared:] = (
            pages_shared
            + r * pages_tail
            + torch.arange(pages_tail, dtype=torch.int32, device=device)
        )
    seq_lens = torch.full((bs,), table_w * 64, dtype=torch.int32, device=device)
    positions = torch.cat(
        [
            torch.arange(
                table_w * 64 - rpr, table_w * 64, dtype=torch.int32, device=device
            )
            for _ in range(bs)
        ]
    )
    t2r = torch.arange(bs, dtype=torch.int32, device=device).repeat_interleave(rpr)

    q = torch.randn((bs * rpr, 4, dim), device=device, dtype=torch.bfloat16)
    cache = torch.randn(
        (total_pages, cmp_ps, 1, dim), device=device, dtype=torch.bfloat16
    )
    if index_fp8:
        q = q.to(torch.float8_e4m3fn).view(torch.uint8)
        cache = cache.to(torch.float8_e4m3fn).view(torch.uint8)

    cols = table_w * cmp_ps
    logits_ref = torch.full(
        (bs * rpr, cols), float("nan"), device=device, dtype=torch.float32
    )
    vis_ref = torch.empty(bs * rpr, dtype=torch.int32, device=device)
    qsa_mqa_paged(
        q,
        cache,
        bt,
        t2r,
        positions,
        seq_lens,
        ratio,
        logits_ref,
        vis_ref,
        rows_per_request=rpr,
    )

    logits_opt = torch.full(
        (bs * rpr, cols), float("nan"), device=device, dtype=torch.float32
    )
    vis_opt = torch.empty(bs * rpr, dtype=torch.int32, device=device)
    req_start, leader, gcols, grows, gnrows = qsa_plan_shared_prefix(
        bt,
        seq_lens,
        positions,
        cmp_ps,
        ratio,
        rows_per_request=rpr,
        min_shared_pages=128,
    )
    qsa_mqa_shared_prefix(q, cache, bt, leader, gcols, grows, gnrows, logits_opt)
    qsa_mqa_paged(
        q,
        cache,
        bt,
        t2r,
        positions,
        seq_lens,
        ratio,
        logits_opt,
        vis_opt,
        rows_per_request=rpr,
        start_col=req_start,
    )
    assert torch.equal(vis_opt, vis_ref)
    valid = torch.arange(cols, device=device) < vis_ref.unsqueeze(1)
    assert torch.equal(logits_opt[valid], logits_ref[valid])


# ---------------------------------------------------------------------------
# 4B. P0 #6c: 1-Pass 12-Bit Histogram Top-K
# ---------------------------------------------------------------------------


def _apply_prefix_tie_rule_cpu(
    values: torch.Tensor, prefix: int, ties: int
) -> list[int]:
    vals = values.to(torch.float32)
    bits = vals.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    valid = vals > -float("inf")
    keys = torch.where(
        valid,
        torch.where((bits >> 31) == 0, bits | 0x80000000, (~bits) & 0xFFFFFFFF),
        torch.zeros_like(bits),
    )
    winners: list[int] = []
    eq_seen = 0
    for idx, k in enumerate(keys.tolist()):
        if k == 0:
            continue
        if k > prefix:
            winners.append(idx)
        elif k == prefix and eq_seen < ties:
            winners.append(idx)
            eq_seen += 1
    return winners


def _exact_topk_block_order_cpu(values: torch.Tensor, k_eff: int) -> list[int]:
    if k_eff <= 0:
        return []
    pairs = [
        (-float(v), i)
        for i, v in enumerate(values.to(torch.float32).tolist())
        if v > -float("inf")
    ]
    pairs.sort()
    return sorted(i for _, i in pairs[:k_eff])


def test_hist12_select_cpu_matches_exact_tie_rule_all_edge_cases():
    from freetoken.kernel.triton.qsa.topk import hist12_select_prefix_cpu

    g = torch.Generator().manual_seed(2026)
    cases = [
        # Realistic positive QSA scores (sum of 4 relus)
        ("qsa_random", torch.relu(torch.randn(4096, 4, generator=g)).sum(-1), 512),
        # Heavy ties right at the threshold (tests lowest-block tie-breaking)
        (
            "heavy_ties",
            torch.tensor([1.5] * 300 + [2.0] * 100 + [1.5] * 400 + [0.5] * 200),
            256,
        ),
        # All equal scores -> 1 pass!
        ("all_equal", torch.full((1024,), 3.25), 128),
        # Mixed negative, -0.0, +0.0, positive, -inf
        (
            "mixed_signs",
            torch.cat(
                [
                    torch.tensor([-float("inf")] * 100),
                    torch.tensor([-0.0, 0.0, -1.0, 1.0, -1e-6, 1e-6]),
                    torch.randn(900, generator=g),
                ]
            ),
            200,
        ),
        # Fewer finite elements than k_eff -> 1 pass!
        (
            "sparse_finite",
            torch.cat(
                [torch.full((900,), -float("inf")), torch.randn(80, generator=g)]
            ),
            512,
        ),
        # k_eff == 0
        ("zero_k", torch.randn(512, generator=g), 0),
        # Exact 12-bit bin boundary: 128 values at 8.0, rest at 1.0 -> k_eff=128 settles in 1 pass!
        (
            "exact_bin",
            torch.cat([torch.full((128,), 8.0), torch.full((896,), 1.0)]),
            128,
        ),
    ]
    for name, vals, k in cases:
        prefix, ties, passes = hist12_select_prefix_cpu(vals, k)
        got = _apply_prefix_tie_rule_cpu(vals, prefix, ties)
        want = _exact_topk_block_order_cpu(vals, k)
        assert got == want, f"hist12 mismatch on {name}"
        if name in ("all_equal", "sparse_finite", "exact_bin"):
            assert passes == 1, f"{name} expected 1 pass, got {passes}"
        elif name == "qsa_random":
            assert passes <= 2, f"{name} expected <=2 passes, got {passes}"


def test_hist12_topk_dispatch_preserves_write_count(monkeypatch):
    import freetoken.kernel.triton.qsa.topk as topk_mod

    cap = _CaptureKernel()
    monkeypatch.setattr(topk_mod, "qsa_select_kernel", cap)

    rows, cols, ratio, token_topk = 3, 2048, 4, 2048
    out_w = token_topk + ratio - 1
    logits = torch.zeros((rows, cols), dtype=torch.float32)
    bt = torch.zeros((rows, 128), dtype=torch.int32)
    t2r = torch.arange(rows, dtype=torch.int32)
    pos = torch.full((rows,), 4000, dtype=torch.int32)
    sl = torch.full((rows,), 4001, dtype=torch.int32)

    # Plain output + hist12 ON
    monkeypatch.setattr(ENV.QSA_HIST_TOPK, "value", True)
    topk_mod.qsa_select(
        logits,
        bt,
        t2r,
        pos,
        sl,
        128,
        16,
        ratio,
        token_topk,
        torch.empty((rows, out_w), dtype=torch.int32),
    )
    assert cap.calls[-1][2]["USE_HIST12"] is True
    assert cap.calls[-1][2]["WRITE_COUNT"] is False

    # WRITE_COUNT=True (+1 column for FlashInfer) + hist12 OFF
    monkeypatch.setattr(ENV.QSA_HIST_TOPK, "value", False)
    topk_mod.qsa_select(
        logits,
        bt,
        t2r,
        pos,
        sl,
        128,
        16,
        ratio,
        token_topk,
        torch.empty((rows, out_w + 1), dtype=torch.int32),
    )
    assert cap.calls[-1][2]["USE_HIST12"] is False
    assert cap.calls[-1][2]["WRITE_COUNT"] is True


@requires_cuda
@pytest.mark.parametrize("columns", [2048, 6000, 12000])
@pytest.mark.parametrize("write_count", [False, True])
def test_hist12_topk_gpu_bit_exact_with_radix8(columns, write_count):
    from freetoken.kernel.triton.qsa.topk import qsa_select, qsa_select_scratch_width

    device = torch.device("cuda")
    torch.manual_seed(314 + columns)
    rows, ratio, token_topk, cmp_ps = 4, 4, 2048, 16
    top_k = token_topk // ratio
    out_w = token_topk + ratio - 1
    pages_per_req = (columns + cmp_ps - 1) // cmp_ps
    bt = (
        torch.arange(pages_per_req, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    t2r = torch.arange(rows, dtype=torch.int32, device=device)
    seq_lens = torch.tensor(
        [columns * ratio, min(columns, 1500) * ratio + 2, 500, 0],
        dtype=torch.int32,
        device=device,
    )
    pos = (seq_lens - 1).clamp_min(0)
    logits = torch.relu(
        torch.randn((rows, columns), device=device, dtype=torch.float32)
    )
    logits[1, 100:400] = 2.5  # force heavy ties

    sw = qsa_select_scratch_width(columns, top_k)
    scratch_a = (
        torch.zeros((rows, sw), dtype=torch.int32, device=device) if sw else None
    )
    scratch_b = (
        torch.zeros((rows, sw), dtype=torch.int32, device=device) if sw else None
    )
    out_h12 = torch.empty(
        (rows, out_w + int(write_count)), dtype=torch.int32, device=device
    )
    out_r8 = torch.empty_like(out_h12)

    qsa_select(
        logits,
        bt,
        t2r,
        pos,
        seq_lens,
        pages_per_req,
        cmp_ps,
        ratio,
        token_topk,
        out_h12,
        scratch_a,
        use_hist12=True,
    )
    qsa_select(
        logits,
        bt,
        t2r,
        pos,
        seq_lens,
        pages_per_req,
        cmp_ps,
        ratio,
        token_topk,
        out_r8,
        scratch_b,
        use_hist12=False,
    )
    assert torch.equal(out_h12, out_r8)
    if scratch_a is not None:
        assert not scratch_a[:, -1].any()


# ---------------------------------------------------------------------------
# 5. P1 #16a: Opt-In TurboQuant 3.5-Bit Cold-Page Host KV Compression
# ---------------------------------------------------------------------------


def test_turboquant_math_orthogonality_and_distortion():
    from freetoken.kvcache.turboquant_host import (
        codebook_distortion,
        haar_rotation,
        lloyd_max_codebook,
    )

    q64 = haar_rotation(42, 64, 0)
    assert q64.shape == (64, 64)
    torch.testing.assert_close(
        q64.T @ q64, torch.eye(64, dtype=torch.float64), atol=1e-12, rtol=1e-12
    )
    assert torch.equal(q64, haar_rotation(42, 64, 0))

    # Symmetry and Theorem 1 MSE bounds
    c3, t3 = lloyd_max_codebook(192, 3)
    c4, t4 = lloyd_max_codebook(64, 4)
    assert c3.numel() == 8 and t3.numel() == 7
    assert c4.numel() == 16 and t4.numel() == 15
    torch.testing.assert_close(c3, -c3.flip(0), atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(c4, -c4.flip(0), atol=1e-12, rtol=1e-12)
    assert codebook_distortion(64, 4) < 0.012
    assert codebook_distortion(192, 3) < 0.040
    assert codebook_distortion(64, 2) < 0.130


@pytest.mark.parametrize(
    "kv_fmt_name", ["fp8_per_token_head", "none", "int8_per_token_head"]
)
@pytest.mark.parametrize("bits", [3.5, 4.0, 3.0])
def test_turboquant_host_arena_capacity_fidelity_lossless_aux_and_idempotency(
    monkeypatch, kv_fmt_name, bits
):
    from freetoken.kvcache.format import KV_FORMATS
    from freetoken.kvcache.qsa_pool import QSAKVCache
    from freetoken.kvcache.turboquant_host import _TurboQuantHostArena

    monkeypatch.setattr(
        "freetoken.kvcache.mha_pool.get_tp_info",
        lambda: DistributedInfo(rank=0, size=1),
    )
    fmt = KV_FORMATS[kv_fmt_name]
    # Exact Qwen3.8-Flash-Next TP=2 geometry (scaled to 4 QSA layers for fast CPU test)
    pool = QSAKVCache(
        num_kv_heads=1,
        num_layers=16,
        head_dim=256,
        num_pages=6,
        page_size=64,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        index_head_dim=128,
        num_index_layers=4,
        index_ratio=4,
        num_req_slots=3,
        layer_ids=(3, 7, 11, 15),
        mrope=True,
        kv_format=fmt,
        index_fp8=True,
    )
    raw_page_bytes = pool.unit_bytes()[0] * 64
    monkeypatch.setattr(ENV.KV_HOST_TURBOQUANT, "value", True)
    monkeypatch.setattr(ENV.KV_HOST_TURBOQUANT_BITS, "value", bits)
    pool.attach_host_pages(4)

    assert isinstance(pool._host_arena, _TurboQuantHostArena)
    tq_page_bytes = pool.host_bytes_per_page()
    assert tq_page_bytes < raw_page_bytes
    # Capacity expands automatically under the same RAM budget (>=2.0x vs FP8, >=3.8x vs BF16 at 3.5-bit)
    if bits == 3.5 and kv_fmt_name == "fp8_per_token_head":
        assert raw_page_bytes / tq_page_bytes > 2.15
        assert pool.num_host_pages >= 8
    elif bits == 3.5 and kv_fmt_name == "none":
        assert raw_page_bytes / tq_page_bytes > 4.0
        assert pool.num_host_pages >= 16

    # Fill pool with realistic structured KV (including outlier channels to exercise 3.5-bit split!)
    g = torch.Generator().manual_seed(17)
    x_f32 = torch.randn(pool._kv_buffer.shape, generator=g, dtype=torch.float32)
    x_f32[..., :32] *= 4.0  # strong outlier channels
    if fmt.name == "none":
        pool._kv_buffer.copy_(x_f32.to(torch.bfloat16))
    elif fmt.name == "fp8_per_token_head":
        amax = x_f32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-10)
        sc = amax / 448.0
        codes = (
            (x_f32 / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
        )
        pool._kv_buffer.copy_(codes)
        pool._scale_buffer.copy_(sc.reshape(pool._scale_buffer.shape))
    else:
        amax = x_f32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-10)
        sc = amax / 127.0
        q_i8 = (x_f32 / sc).round().clamp(-128, 127).to(torch.int8)
        pool._kv_buffer.copy_(q_i8)
        pool._scale_buffer.copy_(sc.reshape(pool._scale_buffer.shape))

    pool._cmp_k_buffer.copy_(
        torch.randint(0, 120, pool._cmp_k_buffer.shape, generator=g, dtype=torch.uint8)
    )
    pool._rope_positions.copy_(
        torch.randint(
            0, 1000, pool._rope_positions.shape, generator=g, dtype=torch.int32
        )
    )
    pool._pending_ring.copy_(
        torch.randn(pool._pending_ring.shape, generator=g).to(torch.bfloat16)
    )

    def _dequant_page(p: int) -> torch.Tensor:
        raw = pool._kv_buffer[:, :, p]
        if fmt.name == "none":
            return raw.float()
        sc_p = pool._scale_buffer[:, :, p * 64 : (p + 1) * 64]
        if fmt.name == "fp8_per_token_head":
            return raw.view(torch.float8_e4m3fn).float() * sc_p
        return raw.float() * sc_p

    orig_kv = _dequant_page(1).clone()
    orig_slab = pool._cmp_k_buffer[:, 16:32].clone()
    orig_rope = pool._rope_positions[64:128].clone()
    orig_untouched_kv = pool._kv_buffer[:, :, 0].clone()
    orig_ring = pool._pending_ring.clone()

    (h,) = pool.alloc_host_pages(1)
    pool.pages_to_host([1], [h])
    pool.fence_host_copies()
    pool._kv_buffer[:, :, 1].zero_()
    pool._cmp_k_buffer[:, 16:32].zero_()
    pool._rope_positions[64:128].zero_()
    pool.pages_from_host([h], [2])

    # Lossless tiers MUST be 100% bit-exact!
    assert torch.equal(pool._cmp_k_buffer[:, 32:48], orig_slab)
    assert torch.equal(pool._rope_positions[128:192], orig_rope)
    assert torch.equal(pool._kv_buffer[:, :, 0], orig_untouched_kv)
    assert torch.equal(pool._pending_ring, orig_ring)

    # Reconstructed KV fidelity
    rec1 = _dequant_page(2)
    rel_mse_1 = float(((rec1 - orig_kv) ** 2).sum() / (orig_kv**2).sum())
    cos_1 = float(
        torch.nn.functional.cosine_similarity(rec1.flatten(), orig_kv.flatten(), dim=0)
    )
    max_mse = 0.025 if bits >= 3.5 else 0.045
    assert rel_mse_1 < max_mse, (
        f"rel_mse={rel_mse_1:.4f} too high for {bits}-bit {kv_fmt_name}"
    )
    assert cos_1 > 0.975, f"cosine={cos_1:.4f} too low for {bits}-bit {kv_fmt_name}"

    # Idempotency check across 4 repeated offload -> onboard cycles (error must not explode)
    cur_page = 2
    for _ in range(4):
        pool.pages_to_host([cur_page], [h])
        pool.fence_host_copies()
        next_page = 3 if cur_page == 2 else 2
        pool._kv_buffer[:, :, next_page].zero_()
        pool.pages_from_host([h], [next_page])
        cur_page = next_page
    rec5 = _dequant_page(cur_page)
    rel_mse_5 = float(((rec5 - orig_kv) ** 2).sum() / (orig_kv**2).sum())
    assert rel_mse_5 < rel_mse_1 * 1.35 + 1e-3, (
        f"round-trip drift: r1={rel_mse_1:.4f}, r5={rel_mse_5:.4f}"
    )

    # Rebuild compatibility
    pool.rebuild(8)
    assert pool.num_free_host_pages == pool.num_host_pages
    pool.close()


def test_turboquant_nvfp4_falls_back_to_lossless_arena(monkeypatch):
    from freetoken.kvcache.format import FP4_E4M3_B16
    from freetoken.kvcache.qsa_pool import QSAKVCache, _QSAHostArena

    monkeypatch.setattr(
        "freetoken.kvcache.mha_pool.get_tp_info",
        lambda: DistributedInfo(rank=0, size=1),
    )
    pool = QSAKVCache(
        num_kv_heads=1,
        num_layers=8,
        head_dim=256,
        num_pages=4,
        page_size=64,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        index_head_dim=128,
        num_index_layers=2,
        index_ratio=4,
        num_req_slots=2,
        layer_ids=(3, 7),
        kv_format=FP4_E4M3_B16,
    )
    monkeypatch.setattr(ENV.KV_HOST_TURBOQUANT, "value", True)
    pool.attach_host_pages(2)
    assert isinstance(pool._host_arena, _QSAHostArena)
    assert pool.num_host_pages == 2


@requires_cuda
@pytest.mark.parametrize("kv_fmt_name", ["fp8_per_token_head", "none"])
def test_turboquant_gpu_triton_round_trip_and_cpu_layout_parity(
    monkeypatch, kv_fmt_name
):
    from freetoken.kvcache.format import KV_FORMATS
    from freetoken.kvcache.qsa_pool import QSAKVCache
    from freetoken.kvcache.turboquant_host import _TurboQuantHostArena

    monkeypatch.setattr(
        "freetoken.kvcache.mha_pool.get_tp_info",
        lambda: DistributedInfo(rank=0, size=1),
    )
    device = torch.device("cuda")
    fmt = KV_FORMATS[kv_fmt_name]
    pool = QSAKVCache(
        num_kv_heads=1,
        num_layers=8,
        head_dim=256,
        num_pages=4,
        page_size=64,
        dtype=torch.bfloat16,
        device=device,
        index_head_dim=128,
        num_index_layers=2,
        index_ratio=4,
        num_req_slots=2,
        layer_ids=(3, 7),
        mrope=True,
        kv_format=fmt,
        index_fp8=True,
    )
    pool.attach_host_pages(
        2, turboquant=True, turboquant_bits=3.5, scale_capacity=False
    )
    assert isinstance(pool._host_arena, _TurboQuantHostArena)
    assert pool._host_arena._gpu_codec_ok

    torch.manual_seed(2026)
    x = torch.randn(pool._kv_buffer.shape, device=device, dtype=torch.float32)
    x[..., :32] *= 4.0
    if fmt.name == "none":
        pool._kv_buffer.copy_(x.to(torch.bfloat16))
    else:
        amax = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-10)
        sc = amax / 448.0
        pool._kv_buffer.copy_(
            (x / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
        )
        pool._scale_buffer.copy_(sc.reshape(pool._scale_buffer.shape))
    pool._cmp_k_buffer.copy_(
        torch.randint(
            0, 120, pool._cmp_k_buffer.shape, device=device, dtype=torch.uint8
        )
    )
    pool._rope_positions.copy_(
        torch.randint(
            0, 1000, pool._rope_positions.shape, device=device, dtype=torch.int32
        )
    )

    orig_slab = pool._cmp_k_buffer[:, 16:32].clone()
    orig_rope = pool._rope_positions[64:128].clone()
    orig_kv = (
        pool._kv_buffer[:, :, 1].float()
        if fmt.name == "none"
        else pool._kv_buffer[:, :, 1].view(torch.float8_e4m3fn).float()
        * pool._scale_buffer[:, :, 64:128]
    )

    (h,) = pool.alloc_host_pages(1)
    pool.pages_to_host([1], [h])
    pool.fence_host_copies()
    pool.pages_from_host([h], [2])
    torch.cuda.synchronize()

    # Cross-check: decode the GPU-encoded cold page on CPU into page 3 -> proves identical binary layout!
    pool._host_arena._decode_pages_cpu([h], [3])

    rec_gpu = (
        pool._kv_buffer[:, :, 2].float()
        if fmt.name == "none"
        else pool._kv_buffer[:, :, 2].view(torch.float8_e4m3fn).float()
        * pool._scale_buffer[:, :, 128:192]
    )
    rec_cpu = (
        pool._kv_buffer[:, :, 3].float()
        if fmt.name == "none"
        else pool._kv_buffer[:, :, 3].view(torch.float8_e4m3fn).float()
        * pool._scale_buffer[:, :, 192:256]
    )
    assert torch.equal(pool._cmp_k_buffer[:, 32:48], orig_slab)
    assert torch.equal(pool._rope_positions[128:192], orig_rope)
    rel_mse = float(((rec_gpu - orig_kv) ** 2).sum() / (orig_kv**2).sum())
    assert rel_mse < 0.025
    torch.testing.assert_close(rec_gpu, rec_cpu, rtol=5e-2, atol=5e-2)
    pool.close()


# ---------------------------------------------------------------------------
# 6. Offline sm_89 Triton PTX/cubin verification (runs on CPU without GPU!)
# ---------------------------------------------------------------------------


def test_triton_sm89_offline_ptx_and_fba3c13e_invariant(monkeypatch, tmp_path):
    """Compile representative QSA & TurboQuant Triton kernels to sm_89 PTX + cubin.

    Proves:
    - All new/modified kernels compile cleanly for RTX 6000 Ada (sm_89) with valid cubin.
    - Zero Hopper/Blackwell-only PTX opcodes (wgmma, tcgen05, tma, cp.async.bulk.tensor).
    - Critical fba3c13e invariant holds in generated sm_89 PTX for both shared-prefix and
      suffix QSA score kernels: native sm_89 e4m3 conversion + exact .f16 MMA, NEVER native
      e4m3 MMA on sm_89.
    """
    import triton
    import triton.language as tl
    from freetoken.kernel.triton.qsa import attend, score, topk, union_attend
    from freetoken.kvcache import turboquant_host as tq
    from freetoken.kvcache.format import KV_FORMATS
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.compiler import compile as triton_compile

    target = GPUTarget("cuda", 89, 32)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton_sm89_cache"))

    dtype_map = {
        torch.float16: "fp16",
        torch.bfloat16: "bf16",
        torch.float32: "fp32",
        torch.int8: "i8",
        torch.uint8: "u8",
        torch.int32: "i32",
        torch.int64: "i64",
        torch.bool: "i1",
    }

    def _sig_of(v):
        if isinstance(v, torch.Tensor):
            return "*" + dtype_map[v.dtype]
        if isinstance(v, bool):
            return "i1"
        if isinstance(v, int):
            return "i32"
        if isinstance(v, float):
            return "fp32"
        return "constexpr"

    compiled_names: list[str] = []

    def _intercept(self, grid):
        def _runner(*args, **kwargs):
            options = {}
            bound = {self.arg_names[i]: a for i, a in enumerate(args)}
            for k, v in kwargs.items():
                if k in ("num_warps", "num_stages", "num_ctas", "maxnreg"):
                    options[k] = v
                else:
                    bound[k] = v
            for p in self.params:
                if p.name not in bound and p.default is not p.empty:
                    bound[p.name] = p.default
            cx_idx = set(self.constexprs)
            sig, cx = {}, {}
            for i, name in enumerate(self.arg_names):
                val = bound[name]
                if i in cx_idx or val is None:
                    cx[name] = val
                else:
                    sig[name] = _sig_of(val)
            compiled = triton_compile(
                ASTSource(fn=self, signature=sig, constexprs=cx),
                target=target,
                options=options,
            )
            ptx = compiled.asm.get("ptx", "")
            assert ".target sm_89" in ptx
            assert compiled.asm.get("cubin"), f"{self.__name__} missing sm_89 cubin"
            for bad in ("wgmma.", "tcgen05.", "cp.async.bulk.tensor", "tma."):
                assert bad not in ptx, f"{self.__name__} emitted non-sm_89 op {bad}"
            if self.__name__ in (
                "_qsa_mqa_shared_prefix_kernel",
                "_qsa_mqa_paged_kernel",
            ) and cx.get("FP8"):
                mma_lines = "\n".join(
                    line for line in ptx.splitlines() if "mma.sync.aligned" in line
                )
                assert "e4m3" not in mma_lines, "fba3c13e violated: e4m3 MMA on sm_89!"
                assert ".f16" in mma_lines, "expected exact .f16 MMA on sm_89!"
                assert "e4m3" in ptx, "expected native sm_89 e4m3 conversion!"
            compiled_names.append(self.__name__)

        return _runner

    class _Sm89Driver:
        def get_current_target(self):
            return target

    prev_driver = triton.runtime.driver._active
    try:
        triton.runtime.driver.set_active(_Sm89Driver())
        monkeypatch.setattr(triton.runtime.JITFunction, "__getitem__", _intercept)
        monkeypatch.setattr(score, "sm_count", lambda _idx: 142)

        fmt = KV_FORMATS["fp8_per_token_head"]
        q = torch.zeros(64, 8, 256, dtype=torch.bfloat16)
        k = torch.zeros(16, 64, 1, 256, dtype=torch.uint8)
        v = torch.zeros_like(k)
        ks = torch.ones(16 * 64, 1, dtype=torch.float32)
        vs = torch.ones_like(ks)
        gate = torch.zeros_like(q)
        bt = torch.zeros(2, 64, dtype=torch.int32)
        cu = torch.tensor([0, 32, 64], dtype=torch.int32)
        sl = torch.tensor([2560, 2560], dtype=torch.int32)
        pos = torch.arange(2528, 2560, dtype=torch.int32).repeat(2)
        t2r = torch.cat(
            [torch.zeros(32, dtype=torch.int32), torch.ones(32, dtype=torch.int32)]
        )
        idx = torch.zeros(64, 2048, dtype=torch.int32)

        # 1. Coalesced split-K + merge
        attend.qsa_sparse_paged_attention(
            q[:4],
            k,
            v,
            idx[:4],
            bt,
            t2r[:4],
            positions=pos[:4],
            kv_format=fmt,
            k_scale=ks,
            v_scale=vs,
            output_gate=gate[:4],
        )
        # 2. Dense bypass
        attend.qsa_dense_paged_attention(
            q,
            k,
            v,
            bt,
            cu,
            torch.tensor([32, 32], dtype=torch.int32),
            torch.arange(32, dtype=torch.int32).repeat(2),
            32,
            kv_format=fmt,
            k_scale=ks,
            v_scale=vs,
            output_gate=gate,
        )
        # 3. Union-grouped prefill
        g_sz = union_attend.union_group_shape(8)[0]
        gmap = union_attend.qsa_union_group_map(
            cu, sl, group_rows=g_sz, compress_ratio=4, device=q.device
        )
        union_attend.qsa_union_paged_attention(
            q,
            k,
            v,
            idx,
            bt,
            sl,
            pos,
            gmap,
            compress_ratio=4,
            block_topk=512,
            kv_format=fmt,
            k_scale=ks,
            v_scale=vs,
            output_gate=gate,
        )
        # 4. Shared-prefix planner + score + suffix score (FP8 exact fba3c13e path)
        bs, tw, max_g = 8, 256, 4
        bt_s = torch.zeros(bs, tw, dtype=torch.int32)
        sl_s = torch.full((bs,), 160 * 64, dtype=torch.int32)
        pos_s = torch.full((bs,), 160 * 64 - 1, dtype=torch.int32)
        req_sc = torch.zeros(bs, dtype=torch.int32)
        req_asg = torch.zeros(bs, dtype=torch.int32)
        g_lead = torch.zeros(max_g, dtype=torch.int32)
        g_cols = torch.zeros(max_g, dtype=torch.int32)
        g_rows = torch.zeros(max_g, 16, dtype=torch.int32)
        g_nrows = torch.zeros(max_g, dtype=torch.int32)
        score._qsa_plan_shared_prefix_kernel[(1,)](
            bt_s,
            sl_s,
            pos_s,
            req_sc,
            req_asg,
            g_lead,
            g_cols,
            g_rows,
            g_nrows,
            bt_s.stride(0),
            g_rows.stride(0),
            bs,
            128,
            512,
            PAGE_TABLE_WIDTH=tw,
            CMP_PAGE_SIZE=16,
            COMPRESS_RATIO=4,
            BLOCK_N=64,
            ROWS_PER_REQ=1,
            ROWS_PER_REQ_PAD=1,
            GROUP_ROWS=16,
            MAX_GROUPS=max_g,
            MAX_GROUPS_PAD=4,
            MAX_REQS_PAD=8,
            SCAN_PAGES=128,
            num_warps=1,
        )
        q_idx = torch.zeros(bs, 4, 128, dtype=torch.uint8)
        k_idx = torch.zeros(32, 16, 1, 128, dtype=torch.uint8)
        logits = torch.zeros(bs, 256 * 16, dtype=torch.float32)
        score.qsa_mqa_shared_prefix(
            q_idx, k_idx, bt_s, g_lead, g_cols, g_rows, g_nrows, logits
        )
        score.qsa_mqa_paged(
            q_idx,
            k_idx,
            bt_s,
            torch.arange(bs, dtype=torch.int32),
            pos_s,
            sl_s,
            compress_ratio=4,
            logits=logits,
            visible_blocks=torch.zeros(bs, dtype=torch.int32),
            min_scored=512,
            start_col=req_sc,
        )
        # 4b. 1-pass 12-bit histogram top-k (with WRITE_COUNT=True)
        monkeypatch.setattr(ENV.QSA_HIST_TOPK, "value", True)
        n_cols_tk = 4096
        topk.qsa_select(
            torch.zeros(4, n_cols_tk, dtype=torch.float32),
            torch.zeros(4, 256, dtype=torch.int32),
            torch.arange(4, dtype=torch.int32),
            torch.full((4,), n_cols_tk * 4 - 1, dtype=torch.int32),
            torch.full((4,), n_cols_tk * 4, dtype=torch.int32),
            num_pages=256,
            page_size=16,
            compress_ratio=4,
            token_topk=2048,
            out=torch.zeros(4, 2048 + 4, dtype=torch.int32),
            scratch=torch.zeros(
                4, topk.qsa_select_scratch_width(n_cols_tk, 512), dtype=torch.int32
            ),
        )
        # 5. TurboQuant 3.5-bit fractional FP8 encode + decode
        layout = tq.TurboQuantLayout(
            head_dim=256, page_size=64, num_kv_heads=1, bits=3.5
        )
        regs = layout.regions()
        (w_a0, w_a1), (w_b0, w_b1) = layout.bit_planes
        g_hi, g_lo = layout.group_dims
        b0, b1 = layout.group_bits
        ptrs = torch.zeros(8, dtype=torch.int64)
        tq._tq_encode_fractional_kernel[(2, 8, 1)](
            torch.zeros(2, dtype=torch.int32),
            torch.zeros(2, dtype=torch.int32),
            ptrs,
            ptrs,
            ptrs,
            torch.zeros(256, 256, dtype=torch.float16),
            torch.zeros(8, 1, 32, dtype=torch.uint8),
            1,
            D=256,
            PAGE_SIZE=64,
            ROWS=64,
            SUB_ROWS=32,
            BLOCK_M=32,
            C=layout.chunk_size,
            COLD_PLANE_BYTES=layout.plane_bytes,
            BITS0=b0,
            CB0=tq._codebook_constants(g_hi, b0),
            BITS1=b1,
            CB1=tq._codebook_constants(g_lo, b1),
            OFF_A0=regs["A0"],
            W_A0=w_a0,
            OFF_A1=regs["A1"],
            W_A1=w_a1,
            OFF_B0=regs["B0"],
            W_B0=w_b0,
            OFF_B1=regs["B1"],
            W_B1=w_b1,
            OFF_SCALE=regs["scale"],
            OFF_MASK=regs["mask"],
            KV_FMT="fp8_per_token_head",
            HOT_ELEM=tl.uint8,
            num_warps=4,
        )
        tq._tq_decode_fractional_kernel[(2, 8, 1)](
            torch.zeros(2, dtype=torch.int32),
            torch.zeros(2, dtype=torch.int32),
            ptrs,
            ptrs,
            ptrs,
            torch.zeros(256, 256, dtype=torch.float16),
            torch.zeros(2, 16, dtype=torch.float32),
            1,
            D=256,
            PAGE_SIZE=64,
            ROWS=64,
            SUB_ROWS=32,
            BLOCK_M=32,
            C=layout.chunk_size,
            COLD_PLANE_BYTES=layout.plane_bytes,
            OFF_A0=regs["A0"],
            W_A0=w_a0,
            OFF_A1=regs["A1"],
            W_A1=w_a1,
            OFF_B0=regs["B0"],
            W_B0=w_b0,
            OFF_B1=regs["B1"],
            W_B1=w_b1,
            OFF_SCALE=regs["scale"],
            OFF_MASK=regs["mask"],
            KV_FMT="fp8_per_token_head",
            HOT_ELEM=tl.uint8,
            num_warps=4,
        )
    finally:
        triton.runtime.driver._active = prev_driver

    assert set(compiled_names) == {
        "_qsa_sparse_paged_gqa_splitk_kernel",
        "_qsa_merge_splitk_kernel",
        "_qsa_dense_paged_gqa_kernel",
        "_qsa_union_scatter_kernel",
        "_qsa_union_compact_kernel",
        "_qsa_union_attn_kernel",
        "_qsa_plan_shared_prefix_kernel",
        "_qsa_mqa_shared_prefix_kernel",
        "_qsa_mqa_paged_kernel",
        "qsa_select_kernel",
        "_tq_encode_fractional_kernel",
        "_tq_decode_fractional_kernel",
    }
