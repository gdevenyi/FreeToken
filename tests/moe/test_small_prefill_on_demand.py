"""Short prefills load only their routed experts (FREETOKEN_MOE_SMALL_PREFILL_TOKENS) instead of
streaming whole layers; above the threshold, or with it off, the whole-layer path is unchanged."""

import freetoken.layers.moe as moe_mod
import pytest
import torch
from freetoken.distributed import set_tp_info, try_get_tp_info


def _layer_and_cache(
    device, num_experts=8, top_k=2, hidden=16, inter=32, cache_size=None
):
    from freetoken.layers.moe import OffloadMoELayer
    from freetoken.layers.quantization import NoQuantConfig
    from freetoken.moe.offload_cache import OffloadMoeCache

    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)
    layer = OffloadMoELayer(
        0,
        num_experts,
        top_k,
        hidden,
        inter,
        quant_config=NoQuantConfig(),
        prefix="model.layers.0.mlp.experts",
    )
    cache = OffloadMoeCache(
        num_layers=1,
        num_experts=num_experts,
        cache_size=cache_size or num_experts,
        device=device,
    )
    g = torch.Generator().manual_seed(0)
    banks = {
        "gate_up": torch.randn(
            num_experts, 2 * inter, hidden, generator=g, dtype=torch.bfloat16
        )
        * 0.1,
        "down": torch.randn(
            num_experts, hidden, inter, generator=g, dtype=torch.bfloat16
        )
        * 0.1,
    }
    if device.type == "cuda":
        # the fetch reads host rows zero-copy: pageable memory only works where the driver maps it (HMM)
        banks = {k: v.pin_memory() for k, v in banks.items()}
    cache.set_bank_sources({k: [v] for k, v in banks.items()})
    layer.offload_cache = cache
    return layer, cache


@pytest.mark.parametrize(
    "tokens, threshold, on_demand",
    [
        (3, 8, True),
        (8, 8, True),
        (9, 8, False),
        (3, 0, False),
    ],
)
def test_small_prefill_dispatch(monkeypatch, tokens, threshold, on_demand):
    layer, cache = _layer_and_cache(torch.device("cpu"))
    monkeypatch.setattr(moe_mod, "_SMALL_PREFILL_TOKENS", threshold)
    calls = []
    monkeypatch.setattr(
        cache, "ensure_experts", lambda layer_id, ids: calls.append("ensure")
    )
    monkeypatch.setattr(
        cache, "materialize_layer", lambda layer_id: calls.append("materialize")
    )
    monkeypatch.setattr(cache, "copy_missing", lambda: calls.append("copy"))
    monkeypatch.setattr(
        cache, "begin_prefill", lambda: calls.append("begin_prefill"), raising=False
    )
    got = {}

    def fake_gemm(cache_, hs, w, ids, *, views, n, alphas, is_prefill):
        got.update(n=n, is_prefill=is_prefill)
        return hs

    monkeypatch.setattr(layer, "_expert_gemm", fake_gemm)
    hs = torch.randn(tokens, 16)
    layer._prefill_routed(
        hs, torch.full((tokens, 2), 0.5), torch.zeros(tokens, 2, dtype=torch.int32)
    )
    if on_demand:
        assert calls == ["ensure", "copy"] and got == {"n": None, "is_prefill": False}
    else:
        assert (
            "ensure" not in calls
            and "begin_prefill" not in calls[1:]
            and got["n"] == layer.num_experts
        )


def _record_paths(monkeypatch, layer, cache):
    """Stub the cache movement and the GEMM; log each call and what the GEMM was handed."""
    calls, got = [], {}

    def ensure(layer_id, ids):
        calls.append(("ensure", ids.tolist()))
        ids.add_(100)  # the LRU kernel rewrites its query to slot ids in place

    monkeypatch.setattr(cache, "ensure_experts", ensure)
    monkeypatch.setattr(
        cache, "materialize_layer", lambda layer_id: calls.append(("materialize",))
    )
    monkeypatch.setattr(cache, "copy_missing", lambda: calls.append(("copy",)))

    def fake_gemm(cache_, hs, w, ids, *, views, n, alphas, is_prefill):
        got.update(ids=ids.tolist(), n=n, is_prefill=is_prefill)
        return hs

    monkeypatch.setattr(layer, "_expert_gemm", fake_gemm)
    return calls, got


def test_small_prefill_leaves_an_unpinned_layer_on_the_whole_layer_path(monkeypatch):
    # an unpinned (locked) layer's copy_missing is the whole-layer pageable copy, which presumes
    # position == expert id and cannot serve an LRU slot remap
    layer, cache = _layer_and_cache(torch.device("cpu"))
    monkeypatch.setattr(moe_mod, "_SMALL_PREFILL_TOKENS", 8)
    cache._unpinned_layers = frozenset({layer.layer_id})
    calls, got = _record_paths(monkeypatch, layer, cache)
    layer._prefill_routed(
        torch.randn(3, 16),
        torch.full((3, 2), 0.5),
        torch.zeros(3, 2, dtype=torch.int32),
    )
    assert calls == [("materialize",), ("copy",)] and got["n"] == layer.num_experts


def test_small_prefill_path_does_not_depend_on_how_many_experts_a_layer_routes_to(
    monkeypatch,
):
    # 6 distinct experts in an 8-slot cache: every layer of a short prefill still takes the
    # on-demand path, so no layer can fall back into an overlap buffer that was never begun
    layer, cache = _layer_and_cache(torch.device("cpu"))
    monkeypatch.setattr(moe_mod, "_SMALL_PREFILL_TOKENS", 8)
    monkeypatch.setattr(moe_mod, "_ENSURE_CHUNK_IDS", 4)
    calls, got = _record_paths(monkeypatch, layer, cache)
    ids = torch.tensor([[5, 0], [1, 7], [2, 5], [4, 0]], dtype=torch.int32)
    layer._prefill_routed(torch.randn(4, 16), torch.full((4, 2), 0.5), ids.clone())
    assert calls == [("ensure", [0, 1, 2, 4]), ("copy",), ("ensure", [5, 7]), ("copy",)]
    assert got == {"ids": (ids + 100).tolist(), "n": None, "is_prefill": False}


def test_ensure_unique_refuses_more_experts_than_the_cache_holds(monkeypatch):
    layer, cache = _layer_and_cache(torch.device("cpu"))
    _record_paths(monkeypatch, layer, cache)
    cache.pool_sizes = [4]  # a pool below the engine's num_experts floor
    ids = torch.tensor([[5, 0], [1, 7], [2, 5], [4, 0]], dtype=torch.int32)
    with pytest.raises(AssertionError, match="exceed"):
        layer._ensure_unique(cache, ids)


@pytest.mark.parametrize("ep_size", [1, 2])
@pytest.mark.parametrize("grouped", [False, True])
def test_small_prefill_waves_when_routed_experts_exceed_pool(
    monkeypatch, ep_size: int, grouped: bool
):
    # Mixed-quant GGUFs (e.g. Unsloth UD-Q4_K_XL layer 2) can allocate a per-format pool smaller
    # than num_experts. _prefill_routed must partition unique routed experts into <= pool waves
    # and sum partial outputs without falling back to materialize_layer / staging buffers.
    layer, cache = _layer_and_cache(
        torch.device("cpu"), num_experts=8, top_k=2, cache_size=8
    )
    cache.pool_sizes = [4]  # simulate a 1-layer mixed-quant pool (< num_experts)
    layer.ep_size = ep_size
    monkeypatch.setattr(moe_mod, "_SMALL_PREFILL_TOKENS", 16)
    monkeypatch.setattr(moe_mod, "_SMALL_PREFILL_GROUPED_ROUTES", 4 if grouped else 0)
    monkeypatch.setattr(moe_mod, "_ENSURE_CHUNK_IDS", 4)

    materialized = []
    monkeypatch.setattr(
        cache, "materialize_layer", lambda lid: materialized.append(lid)
    )
    ensure_waves: list[list[int]] = []
    slot_to_expert: dict[int, int] = {}

    def fake_ensure(layer_id, ids):
        exps = ids.tolist()
        ensure_waves.append(exps)
        for idx, e in enumerate(exps):
            slot = idx % cache.active_pool_slots(layer_id)
            slot_to_expert[slot] = e
            ids[idx] = slot

    monkeypatch.setattr(cache, "ensure_experts", fake_ensure)
    monkeypatch.setattr(cache, "copy_missing", lambda: None)

    g = torch.Generator().manual_seed(13)
    expert_weights = torch.randn(8, 16, 16, generator=g)
    hs = torch.randn(5, 16, generator=g)
    w = torch.softmax(torch.randn(5, 2, generator=g), dim=-1)
    if ep_size == 1:
        ids = torch.tensor([[5, 0], [1, 7], [2, 5], [4, 0], [6, 3]], dtype=torch.int32)
    else:
        ids = torch.tensor(
            [[5, -1], [1, 7], [-1, 2], [4, 0], [6, -1]], dtype=torch.int32
        )
        w = torch.where(ids >= 0, w, 0.0)

    # Track per-wave bank views so _select_bank_rows carries exact expert payloads
    bank_rows = cache.pool_bank_views(0)

    def sync_pool_copy():
        for slot, e in slot_to_expert.items():
            bank_rows[0][slot, 0, 0] = float(e)

    monkeypatch.setattr(cache, "copy_missing", sync_pool_copy)

    def fake_gemm(cache_, x, weights, slot_ids, *, views, n, alphas, is_prefill):
        out = torch.zeros_like(x)
        for t in range(x.shape[0]):
            for k in range(slot_ids.shape[1]):
                s = int(slot_ids[t, k].item())
                if s < 0:
                    continue
                e = int(round(float(views[0][s, 0, 0].item())))
                out[t] += float(weights[t, k].item()) * (x[t] @ expert_weights[e].T)
        return out

    monkeypatch.setattr(layer, "_expert_gemm", fake_gemm)
    got = layer._prefill_routed(hs, w, ids.clone())

    # Reference full unsplit sum
    ref = torch.zeros_like(hs)
    for t in range(hs.shape[0]):
        for k in range(ids.shape[1]):
            e = int(ids[t, k].item())
            if e < 0:
                continue
            ref[t] += float(w[t, k].item()) * (hs[t] @ expert_weights[e].T)

    assert not materialized, (
        "wave path must never touch materialize_layer / staging buffers"
    )
    assert len(ensure_waves) == 2
    assert all(len(wave) <= 4 for wave in ensure_waves)
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_small_prefill_matches_the_whole_layer_path(monkeypatch):
    from freetoken.core import get_global_ctx  # noqa: F401  (layer reads the ctx only in forward())

    dev = torch.device("cuda")
    hs = torch.randn(5, 16, dtype=torch.bfloat16, device=dev) * 0.5
    ids = torch.tensor(
        [[0, 3], [1, 3], [7, 2], [3, 4], [5, 0]], dtype=torch.int32, device=dev
    )
    w = torch.tensor(
        [[0.6, 0.4], [0.5, 0.5], [0.9, 0.1], [0.3, 0.7], [0.2, 0.8]], device=dev
    )
    outs = {}
    for threshold in (0, 8):
        monkeypatch.setattr(moe_mod, "_SMALL_PREFILL_TOKENS", threshold)
        layer, cache = _layer_and_cache(dev, cache_size=32)
        outs[threshold] = _run_and_check_path(
            layer, hs, w, ids, on_demand=threshold > 0
        )
    torch.testing.assert_close(outs[8], outs[0], rtol=2e-2, atol=2e-2)


def _run_and_check_path(layer, hs, w, ids, *, on_demand):
    taken = []
    real = getattr(layer, "_ensure_unique", None)
    if real is not None:
        layer._ensure_unique = lambda cache, t: taken.append(r := real(cache, t)) or r
    out = layer._prefill_routed(hs.clone(), w.clone(), ids.clone()).float()
    assert (bool(taken) and taken[0] is not None) == on_demand
    return out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a_real_sized_small_prefill_fits_the_lru_kernel(monkeypatch):
    # 200 tokens x top-10 = 2000 routed ids against a cache that rounds up to 2048 slots: the
    # LRU kernel's block is next_pow2(ids) x next_pow2(slots), so the raw ids overflow Triton's
    # 1M-element limit, and a 512-id block failed to launch on a full GPU (CUDA OOM). The path
    # must hand it the unique ids in decode-width chunks.
    dev = torch.device("cuda")
    tokens, experts, top_k = 200, 512, 10
    g = torch.Generator(device=dev).manual_seed(1)
    hs = torch.randn(tokens, 16, dtype=torch.bfloat16, device=dev, generator=g) * 0.5
    ids = torch.randint(
        0, experts, (tokens, top_k), dtype=torch.int32, device=dev, generator=g
    )
    w = torch.softmax(torch.randn(tokens, top_k, device=dev, generator=g), dim=-1)
    outs = {}
    for threshold in (0, 1024):
        monkeypatch.setattr(moe_mod, "_SMALL_PREFILL_TOKENS", threshold)
        layer, cache = _layer_and_cache(
            dev, num_experts=experts, top_k=top_k, cache_size=1100
        )
        widths, ensure = [], cache.ensure_experts
        monkeypatch.setattr(
            cache,
            "ensure_experts",
            lambda lid, q: (widths.append(q.numel()), ensure(lid, q))[1],
        )
        outs[threshold] = _run_and_check_path(
            layer, hs, w, ids, on_demand=threshold > 0
        )
    assert widths and max(widths) <= 32, (
        f"LRU ensure widths {sorted(set(widths))}: wider than decode's"
    )
    torch.testing.assert_close(outs[1024], outs[0], rtol=2e-2, atol=2e-2)
