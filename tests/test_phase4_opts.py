"""Phase 3B & Phase 4 GPU/CPU tests: Triton fused QSA output_gate, multiplicity-aware MoE fetch,
K/V-only final-layer prefill parity, and DFlash 2 load-time Int8G32 Marlin quantization."""

from __future__ import annotations

import pytest
import torch

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@requires_cuda
@pytest.mark.parametrize("kv_fmt_name", ["fp8_per_token_head", "none"])
@pytest.mark.parametrize(
    "rows", [5, 520]
)  # rows=5 -> NUM_SPLITS>1, rows=520 -> NUM_SPLITS==1
def test_triton_qsa_fused_output_gate_matches_unfused(kv_fmt_name, rows):
    from freetoken.kernel.triton.kv_rows import store_kv_rows
    from freetoken.kernel.triton.qsa import qsa_sparse_paged_attention
    from freetoken.kvcache.format import FP8_PER_TOKEN_HEAD, NONE

    device = torch.device("cuda")
    torch.manual_seed(42 + rows)
    pages, page_size, kv_heads, q_heads, head_dim = 64, 64, 1, 12, 256
    slots = pages * page_size
    k_raw = (
        torch.randn(slots, kv_heads * head_dim, device=device, dtype=torch.bfloat16)
        * 0.4
    )
    v_raw = (
        torch.randn(slots, kv_heads * head_dim, device=device, dtype=torch.bfloat16)
        * 0.4
    )
    out_loc = torch.arange(slots, device=device, dtype=torch.int32)

    if kv_fmt_name == "fp8_per_token_head":
        kv_fmt = FP8_PER_TOKEN_HEAD
        k_cache = torch.zeros(
            pages, page_size, kv_heads, head_dim, device=device, dtype=torch.uint8
        )
        v_cache = torch.zeros_like(k_cache)
        k_sc = torch.zeros(slots, kv_heads, 1, device=device, dtype=torch.float32)
        v_sc = torch.zeros_like(k_sc)
        store_kv_rows(
            kv_fmt,
            k_raw,
            v_raw,
            out_loc,
            k_cache.view(slots, kv_heads, head_dim),
            v_cache.view(slots, kv_heads, head_dim),
            k_sc,
            v_sc,
        )
        k_sc, v_sc = k_sc.squeeze(-1).contiguous(), v_sc.squeeze(-1).contiguous()
    else:
        kv_fmt = NONE
        k_cache = k_raw.view(pages, page_size, kv_heads, head_dim).contiguous()
        v_cache = v_raw.view(pages, page_size, kv_heads, head_dim).contiguous()
        k_sc = v_sc = None

    block_table = torch.arange(pages, device=device, dtype=torch.int32).unsqueeze(0)
    t2r = torch.zeros(rows, device=device, dtype=torch.int32)
    idx = torch.randint(0, slots, (rows, 2051), device=device, dtype=torch.int32)
    q = torch.randn(rows, q_heads, head_dim, device=device, dtype=torch.bfloat16)
    gate = torch.randn(rows, q_heads, head_dim, device=device, dtype=torch.bfloat16)

    o_unfused = qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        idx,
        block_table,
        t2r,
        kv_format=kv_fmt,
        k_scale=k_sc,
        v_scale=v_sc,
    )
    ref = (o_unfused.float() * torch.sigmoid(gate.float())).to(torch.bfloat16)

    o_fused = qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        idx,
        block_table,
        t2r,
        kv_format=kv_fmt,
        k_scale=k_sc,
        v_scale=v_sc,
        output_gate=gate,
    )
    diff = (ref.float() - o_fused.float()).abs()
    assert diff.max().item() <= 5e-3, f"max diff {diff.max().item()}"
    assert diff.mean().item() <= 1e-4, f"mean diff {diff.mean().item()}"


def _make_hybrid_cache(device: torch.device):
    from freetoken.moe.offload_cache import OffloadMoeCache

    cache = OffloadMoeCache(
        num_layers=2,
        num_experts=16,
        cache_size=20,
        device=device,
        cache_policy="crf",
        prefill_overlap=False,
    )
    cache.hybrid_max_fetch = 1
    return cache


def test_multiplicity_aware_moe_miss_ranking_cpu_reference():
    """A miss routed by 3 tokens outranks a miss routed by 1 token even if the latter has higher CRF."""
    from freetoken.moe.offload_kernels import crf_hybrid_step_reference

    cache = _make_hybrid_cache(torch.device("cpu"))
    # Give expert 2 high historical CRF/recency, expert 7 zero historical CRF/recency.
    cache.expert_crf[0, 2] = 5.0
    cache.expert_recency[0, 2] = 10
    cache.step.fill_(10)
    # Batch has expert 7 routed 3 times and expert 2 routed 1 time (both missing), cap max_fetch=1.
    eids = torch.tensor([[7, 2], [7, -1], [7, -1]], dtype=torch.int32)
    wts = torch.ones_like(eids, dtype=torch.float32)
    routes = crf_hybrid_step_reference(cache, 0, eids, wts, max_fetch=1)
    assert int(cache.num_indices.item()) == 1
    assert int(cache.src_indices[0].item()) == 7
    assert (routes.gpu_slots[:, 0] >= 0).all()
    assert int(routes.cpu_ids[0, 1].item()) == 2


@requires_cuda
def test_multiplicity_aware_moe_miss_ranking_gpu_triton():
    """GPU Triton hybrid ensure prioritizes multi-token misses matching crf_hybrid_step_reference."""
    from freetoken.moe.offload_kernels import ensure_experts_hybrid

    device = torch.device("cuda")
    cache = _make_hybrid_cache(device)
    cache.expert_crf[0, 2] = 5.0
    cache.expert_recency[0, 2] = 10
    cache.step.fill_(10)
    eids = torch.tensor([[7, 2], [7, -1], [7, -1]], dtype=torch.int32, device=device)
    wts = torch.ones_like(eids, dtype=torch.float32)
    routes = ensure_experts_hybrid(cache, 0, eids, wts, max_fetch=1)
    assert int(cache.num_indices.item()) == 1
    assert int(cache.src_indices[0].item()) == 7
    assert (routes.gpu_slots[:, 0] >= 0).all()
    assert int(routes.cpu_ids[0, 1].item()) == 2


@requires_cuda
def test_qsa_forward_kv_only_is_bit_exact_on_all_caches():
    """Qwen4ExpAttention.forward_kv_only writes bitwise-identical K/V, cmp slab, and ring vs full forward."""
    from tests.models.qwen4_exp.common import Fixture, parsed_config

    config = parsed_config()
    qsa_layer = next(
        i for i in range(config.num_layers) if not config.is_linear_layer(i)
    )
    torch.manual_seed(99)
    x = torch.randn(300, config.hidden_size, device="cuda", dtype=torch.bfloat16) * 0.2

    fix_full = Fixture(config, num_pages=32)
    attn_full = fix_full.layer(qsa_layer)
    sd = {k: v.clone() for k, v in attn_full.state_dict().items()}
    req_full = fix_full.req(0, 0, 300)
    batch_full = fix_full.batch([req_full], "prefill")
    attn_full.forward(x, batch_full)
    k_full = fix_full.pool.k_cache(qsa_layer).clone()
    v_full = fix_full.pool.v_cache(qsa_layer).clone()
    cmp_full = fix_full.pool.cmp_k_cache(0)[: fix_full.pool.cmp_scratch_base].clone()
    ring_full = fix_full.pool.pending_ring(0).clone()

    fix_kv = Fixture(config, num_pages=32)
    attn_kv = fix_kv.layer(qsa_layer)
    attn_kv.load_state_dict(sd)
    req_kv = fix_kv.req(0, 0, 300)
    batch_kv = fix_kv.batch([req_kv], "prefill")
    attn_kv.forward_kv_only(x, batch_kv)

    assert torch.equal(k_full, fix_kv.pool.k_cache(qsa_layer))
    assert torch.equal(v_full, fix_kv.pool.v_cache(qsa_layer))
    assert torch.equal(
        cmp_full, fix_kv.pool.cmp_k_cache(0)[: fix_kv.pool.cmp_scratch_base]
    )
    assert torch.equal(ring_full, fix_kv.pool.pending_ring(0))


@requires_cuda
def test_dflash2_int8_g32_quantization_parity(monkeypatch):
    """DFlash2DraftModel with Int8G32 Marlin projections matches BF16 forward_block closely."""
    from freetoken.distributed import set_tp_info, try_get_tp_info
    from freetoken.layers.int8_g32 import Int8G32Linear, quantize_int8_g32
    from freetoken.layers.quantization import NoQuantConfig, finalize_quant
    from freetoken.models.dflash.config import DFlashDraftConfig
    from freetoken.models.dflash.model import DFlash2DraftModel

    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)

    device = torch.device("cuda")
    dtype = torch.bfloat16
    cfg = DFlashDraftConfig(
        num_layers=1,
        hidden_size=256,
        intermediate_size=512,
        num_heads=4,
        num_kv_heads=2,
        head_dim=64,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        vocab_size=512,
        hidden_act="silu",
        window=16,
        block_size=5,
        mask_token_id=1,
        target_layer_ids=(0, 1),
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=32,
        selector_top_k=8,
        num_target_layers=4,
    )

    class _FakeTarget:
        class _Model:
            def __init__(self):
                from freetoken.layers import VocabParallelEmbedding

                self.embed_tokens = VocabParallelEmbedding(512, 256)

        def __init__(self):
            from freetoken.layers import ParallelLMHead

            self.model = self._Model()
            self.lm_head = ParallelLMHead(512, 256)

    torch.manual_seed(7)
    target = _FakeTarget()
    for t in (
        *target.model.embed_tokens.state_dict().values(),
        *target.lm_head.state_dict().values(),
    ):
        t.data = torch.randn_like(t, device=device, dtype=dtype) * 0.05

    from freetoken.utils import torch_dtype

    with torch.device(device), torch_dtype(dtype):
        bf16_draft = DFlash2DraftModel(cfg, target, NoQuantConfig(), int8_dense=False)
        for t in bf16_draft.state_dict().values():
            t.normal_(0.0, 0.05)
        q_rows = bf16_draft.num_local_heads * cfg.head_dim
        bf16_draft._kv_all = (
            bf16_draft.layers.op_list[0]
            .self_attn.qkv_proj.weight[q_rows:]
            .unsqueeze(0)
            .contiguous()
        )
        bf16_draft._k_norms = torch.stack(
            [l.self_attn.k_norm.weight for l in bf16_draft.layers.op_list]
        ).contiguous()
        bf16_draft._mask_embedding = target.model.embed_tokens.forward(
            torch.tensor([1], device=device)
        )[0]

        int8_draft = DFlash2DraftModel(cfg, target, NoQuantConfig(), int8_dense=True)
        assert isinstance(int8_draft.fc, Int8G32Linear)
        assert isinstance(
            int8_draft.layers.op_list[0].self_attn.qkv_proj, Int8G32Linear
        )
        assert isinstance(int8_draft.layers.op_list[0].self_attn.o_proj, Int8G32Linear)
        assert isinstance(int8_draft.layers.op_list[0].mlp.gate_up_proj, Int8G32Linear)
        assert isinstance(int8_draft.layers.op_list[0].mlp.down_proj, Int8G32Linear)
        assert not isinstance(
            int8_draft.candidate_selector.hidden_projection, Int8G32Linear
        )

        expected = int8_draft.state_dict()
        src_sd = bf16_draft.state_dict()
        loaded = {}
        for name, w in src_sd.items():
            scale_name = f"{name[:-6]}weight_scale" if name.endswith(".weight") else ""
            if expected[name].dtype == torch.int8 and scale_name in expected:
                qw, qs = quantize_int8_g32(w)
                loaded[name] = qw
                loaded[scale_name] = qs
            else:
                loaded[name] = w.clone()
        int8_draft.load_state_dict(loaded)
        for op in (int8_draft.fc, int8_draft.layers, int8_draft.candidate_selector):
            finalize_quant(op)
        int8_draft._kv_all = bf16_draft._kv_all.clone()
        int8_draft._k_norms = bf16_draft._k_norms.clone()
        int8_draft._mask_embedding = bf16_draft._mask_embedding.clone()

    ring_bf16 = bf16_draft.make_dflash_ring(2, 5, 32, 64, device)
    ring_int8 = int8_draft.make_dflash_ring(2, 5, 32, 64, device)
    feats = torch.randn(4, 2 * 256, device=device, dtype=dtype) * 0.2
    pos = torch.arange(4, device=device, dtype=torch.int32)
    rows = torch.zeros(4, device=device, dtype=torch.int64)
    bf16_draft.store_context(bf16_draft.context_rows(feats), pos, rows, ring_bf16)
    int8_draft.store_context(int8_draft.context_rows(feats), pos, rows, ring_int8)

    bonus = torch.tensor([5], device=device, dtype=torch.int64)
    starts = torch.tensor([4], device=device, dtype=torch.int64)
    r_idx = torch.tensor([0], device=device, dtype=torch.int64)
    out_bf16 = bf16_draft.forward_block(bonus, starts, r_idx, ring_bf16)
    out_int8 = int8_draft.forward_block(bonus, starts, r_idx, ring_int8)
    cos = torch.nn.functional.cosine_similarity(
        out_bf16.float().flatten(), out_int8.float().flatten(), dim=0
    ).item()
    assert cos > 0.998, f"DFlash2 Int8G32 vs BF16 cosine too low: {cos}"
