import os
from collections.abc import Iterator
from typing import TYPE_CHECKING

import torch

from freetoken.core import get_global_ctx
from freetoken.distributed import (
    SINGLE_GROUP,
    ParallelGroup,
    TorchDistributedImpl,
    get_tp_info,
    try_get_parallel,
)
from freetoken.moe import is_offload_moe_strategy, split_check
from freetoken.moe.fused import fused_topk
from freetoken.moe.offload_cache import OffloadMoeCache

from .base import BaseOP
from .quantization import ExpertView, LayerKind, QuantConfig, quant_method_for

if TYPE_CHECKING:
    from freetoken.layers.quantization.moe.shard import Interval
    from freetoken.models.config import ModelConfig

# Router decision (topk_weights[float32], topk_ids[int32]) for models whose router
# is computed outside the MoE layer. Such models call ``routed_forward`` with a
# precomputed routing instead of going through the generic softmax+top-k path.
TopK = tuple[torch.Tensor, torch.Tensor]

# Hybrid decode overlaps the CPU overflow GEMV behind the GPU PCIe fetch + GEMM by
# default. Set FREETOKEN_HYBRID_OVERLAP=0 to force the serial path (CPU sync before the
# GPU work) -- a measurement-only escape hatch to A/B the overlap benefit.
_HYBRID_OVERLAP = os.getenv("FREETOKEN_HYBRID_OVERLAP", "1") != "0"
# Prefills of at most this many tokens load only their routed experts (the decode path's
# on-demand LRU) instead of streaming every expert of every layer; 0 = off.
_SMALL_PREFILL_TOKENS = int(os.getenv("FREETOKEN_MOE_SMALL_PREFILL_TOKENS", "0"))
# ids per LRU ensure in that path: the kernel's block is next_pow2(ids) x next_pow2(slots), and a
# block much wider than decode's spills to local memory whose launch reservation can OOM
_ENSURE_CHUNK_IDS = 32
# When a small-prefill batch has at least this many total (token, top_k) routes, compact the
# touched slots into [U, ...] views and run the grouped Tensor Core prefill GEMM instead of
# launching hundreds of independent SIMT decode GEMVs (0 = always use decode GEMV).
_SMALL_PREFILL_GROUPED_ROUTES = int(os.getenv("FREETOKEN_MOE_GROUPED_ROUTES", "160"))


def _select_bank_rows(
    v: torch.Tensor, idx: torch.Tensor, pad_bytes: int
) -> torch.Tensor:
    """Gather rows ``idx`` from bank view ``v``, preserving ``pad_bytes`` zeroed tail bytes for MMQ."""
    if pad_bytes <= 0 or idx.numel() == 0 or v.numel() == 0:
        return v.index_select(0, idx)
    n = int(idx.numel())
    row_bytes = v[0].numel() * v.element_size()
    data_bytes = n * row_bytes
    buf = torch.empty(data_bytes + pad_bytes, dtype=torch.uint8, device=v.device)
    out = buf[:data_bytes].view(v.dtype).view(n, *v.shape[1:])
    torch.index_select(v, 0, idx, out=out)
    buf[data_bytes:].zero_()
    return out


class MoELayer(BaseOP):
    """Resident routed experts.

    The expert format comes from ``quant_method`` (declared by ``create_weights``, run by
    ``apply``); without a ``quant_config`` the experts are plain bf16. The gated activation is
    ``act(clamp(g, limit) * alpha) * (clamp(u) + beta)`` with ``interleaved`` gate|up rows
    for gpt-oss."""

    quant_layer_kind = LayerKind.MOE

    def __init__(
        self,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        renormalize: bool = True,
        activation: str = "silu",
        apply_router_weight_on_input: bool = False,
        allocate_experts: bool = True,
        *,
        alpha: float = 1.0,
        beta: float = 0.0,
        limit: float | None = None,
        interleaved: bool = False,
        has_bias: bool = False,
        layer_id: int | None = None,
        strategy: str = "resident",
        decode_target: str = "gpu",
        expert_shard: "Interval | tuple[int, int] | None" = None,
        group: "ParallelGroup | None" = None,
        quant_config: QuantConfig | None = None,
        prefix: str = "",
        moe_ep: bool | None = None,
    ):
        super().__init__()
        from freetoken.models.config import moe_ep_slice

        self.global_num_experts = num_experts
        self.top_k = top_k
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size

        state = try_get_parallel()
        if group is None:
            if state is not None:
                group = state.tp
            else:
                # Legacy fallback for standalone tests that monkeypatch layers.moe.get_tp_info directly.
                tp_info = get_tp_info()
                group = (
                    SINGLE_GROUP
                    if tp_info.size == 1
                    else ParallelGroup(
                        tp_info.rank, tp_info.size, impl=TorchDistributedImpl()
                    )
                )
        self._group = group
        if expert_shard is None and state is not None:
            expert_shard = state.expert_shard
        # expert tensor parallelism: this rank computes expert_shard of every expert and the group sums them; the shard
        # is the kernels' whole local geometry, so they see a TP 1 layer of that width
        self.expert_shard: tuple[int, int] | None = None
        if expert_shard is not None:
            start, stop = (
                expert_shard
                if isinstance(expert_shard, tuple)
                else (expert_shard.start, expert_shard.stop)
            )
            if not 0 <= start < stop <= intermediate_size:
                raise ValueError(
                    f"expert shard [{start}, {stop}) is outside [0, {intermediate_size})"
                )
            self.expert_shard = (start, stop)
            self.tp_rank, self.tp_size = 0, 1
            self.ep_size, self.ep_offset, self.num_experts = 1, 0, num_experts
        else:
            self.tp_rank, self.tp_size = group.rank, group.size
            self.ep_size, self.ep_offset, self.num_experts = moe_ep_slice(
                num_experts, moe_ep=moe_ep, tp_info=group
            )
        self.renormalize = renormalize
        self.activation = activation
        self.apply_router_weight_on_input = apply_router_weight_on_input
        self.alpha = alpha
        self.beta = beta
        self.limit = limit
        self.interleaved = interleaved
        self.has_bias = has_bias
        self.layer_id = layer_id
        self.strategy = strategy
        self.decode_target = decode_target
        self.prefix = prefix
        self.quant_method = quant_method_for(quant_config, self, prefix)
        if allocate_experts:
            self.quant_method.create_weights(self)

    def finalize(self) -> None:
        self.quant_method.finalize(self)

    def _check_routes(self, topk_ids: torch.Tensor, topk_weights: torch.Tensor) -> None:
        """FREETOKEN_CHECK_SPLIT_EXPERTS: ranks that split the experts must route alike (moe/split_check.py). Called where
        the routes enter the layer, so a subclass's own data path is covered too."""
        if self.expert_shard is not None:
            split_check.check_routes(self.layer_id, topk_ids, topk_weights)

    def _maybe_all_reduce(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self._group.all_reduce(hidden_states)

    def _remap_ep_routes(
        self,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map global router expert IDs onto this EP rank's local ``[0, num_experts)`` slice,
        marking remote-rank routes inactive (``id = -1``, ``weight = 0.0``)."""
        if self.ep_size <= 1:
            return topk_weights, topk_ids
        local_ids = topk_ids - self.ep_offset
        valid = (local_ids >= 0) & (local_ids < self.num_experts)
        remapped_ids = torch.where(valid, local_ids, -1).to(torch.int32)
        remapped_w = torch.where(valid, topk_weights, 0.0)
        return remapped_w.contiguous(), remapped_ids.contiguous()

    def _resident_gemm(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        return self.quant_method.apply(
            hidden_states,
            topk_weights,
            topk_ids,
            self.quant_method.resident_view(self),
            layer=self,
            is_prefill=get_global_ctx().batch.is_prefill,
        )

    def routed_forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        reduce: bool = True,
    ) -> torch.Tensor:
        """Expert compute for an externally computed routing decision (``TopK``).

        Same name and shape as ``OffloadMoELayer.routed_forward`` so a model with
        its own router calls ``experts.routed_forward(...)`` without knowing whether
        the experts are resident or offloaded. The shared contract is the offload
        one: ``topk_ids`` must be safe to mutate in place (the offload decode
        rewrites expert ids into cache slot ids); pass a fresh tensor or a clone.
        The resident path does not mutate it today, but callers must not rely on
        that.

        ``hidden_states`` may also be overwritten by the expert kernel. Compute
        shared branches that need the original input before calling this method.
        ``reduce=False`` returns this rank's partial sum, as on ``OffloadMoELayer``.
        """
        self._check_routes(topk_ids, topk_weights)
        topk_weights, topk_ids = self._remap_ep_routes(topk_weights, topk_ids)
        out = self._resident_gemm(hidden_states, topk_weights, topk_ids)
        return self._maybe_all_reduce(out) if reduce else out

    def forward_local(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Resident routed-expert compute returning this rank's local partial sum (without TP all-reduce)."""
        topk_weights, topk_ids = fused_topk(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=self.top_k,
            renormalize=self.renormalize,
        )
        self._check_routes(topk_ids, topk_weights)
        topk_weights, topk_ids = self._remap_ep_routes(topk_weights, topk_ids)
        return self._resident_gemm(hidden_states, topk_weights, topk_ids)

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor | None = None,
    ):
        return self._maybe_all_reduce(self.forward_local(hidden_states, router_logits))


class OffloadMoELayer(MoELayer):
    def __init__(
        self,
        layer_id: int,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        renormalize: bool = True,
        activation: str = "silu",
        apply_router_weight_on_input: bool = False,
        *,
        alpha: float = 1.0,
        beta: float = 0.0,
        limit: float | None = None,
        interleaved: bool = False,
        has_bias: bool = False,
        strategy: str = "offload",
        decode_target: str = "gpu",
        expert_shard: "Interval | tuple[int, int] | None" = None,
        group: "ParallelGroup | None" = None,
        quant_config: QuantConfig | None = None,
        prefix: str = "",
        moe_ep: bool | None = None,
    ):
        super().__init__(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            renormalize=renormalize,
            activation=activation,
            apply_router_weight_on_input=apply_router_weight_on_input,
            allocate_experts=False,
            alpha=alpha,
            beta=beta,
            limit=limit,
            interleaved=interleaved,
            has_bias=has_bias,
            layer_id=layer_id,
            strategy=strategy,
            decode_target=decode_target,
            expert_shard=expert_shard,
            group=group,
            quant_config=quant_config,
            prefix=prefix,
            moe_ep=moe_ep,
        )
        self.offload_cache: OffloadMoeCache | None = None

    @property
    def skips_inactive_slots(self) -> bool:
        return self.quant_method.kernel.supports_inactive_slots

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor | None = None,
    ):
        topk_weights, topk_ids = fused_topk(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=self.top_k,
            renormalize=self.renormalize,
        )
        return self.routed_forward(hidden_states, topk_weights, topk_ids)

    def routed_forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        reduce: bool = True,
    ) -> torch.Tensor:
        """Expert compute for an externally computed routing decision (``TopK``).

        The entry point for models whose router does not fit ``fused_topk`` (sigmoid
        scores, selection bias, group-limited top-k, ...); identical to ``forward``
        past the router. ``topk_ids`` must be safe to mutate in place (decode
        rewrites expert ids into cache slot ids); pass a fresh tensor or a clone.

        ``hidden_states`` may also be overwritten by the expert kernel. Compute
        shared branches that need the original input before calling this method.
        ``reduce=False`` returns this rank's partial sum, for a caller that adds a shared
        expert's partial before one all-reduce.
        """
        self._check_routes(topk_ids, topk_weights)
        topk_weights, topk_ids = self._remap_ep_routes(topk_weights, topk_ids)
        ctx = get_global_ctx()
        if ctx.batch.is_prefill:
            out = self._prefill_routed(hidden_states, topk_weights, topk_ids)
        else:
            out = self._decode_routed(hidden_states, topk_weights, topk_ids)
        return self._maybe_all_reduce(out) if reduce else out

    def decode_forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor | None = None,
    ):
        topk_weights, topk_ids = fused_topk(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=self.top_k,
            renormalize=self.renormalize,
        )
        self._check_routes(topk_ids, topk_weights)
        topk_weights, topk_ids = self._remap_ep_routes(topk_weights, topk_ids)
        return self._decode_routed(hidden_states, topk_weights, topk_ids)

    def prefill_forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor | None = None,
    ):
        topk_weights, topk_ids = fused_topk(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=self.top_k,
            renormalize=self.renormalize,
        )
        self._check_routes(topk_ids, topk_weights)
        topk_weights, topk_ids = self._remap_ep_routes(topk_weights, topk_ids)
        return self._prefill_routed(hidden_states, topk_weights, topk_ids)

    # ------------------------------------------------------------------
    # Data movement -- one decision tree for every quant format (the banks
    # registry makes the cache machinery bank-count agnostic). Decode loads
    # on demand; prefill streams whole layers, double-buffered when overlap
    # is enabled. The kernels only ever see bank views plus row indices;
    # which kernel runs is decided afterwards, in ``_expert_gemm``.
    # ------------------------------------------------------------------

    def _decode_routed(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """On-demand load: ``load_experts`` makes the routed experts resident and maps
        ``topk_ids`` to their cache slots (in place when one admission takes the step),
        then the GEMM reads the full slot cache. All device-side with fixed shapes, so
        the decode call is CUDA-graph capturable.

        For ``decode_target == "cpu"`` the experts are instead computed on the CPU
        (high RAM bandwidth) straight from the host banks: ship hidden/routing to
        pinned host memory, run the GEMV on the worker pool via host nodes, ship the
        result back. The GPU slot cache is untouched (topk_ids keep their raw expert
        ids), so no ``ensure_experts``/``copy_missing`` here."""
        cache = self.offload_cache
        assert cache is not None
        if cache.is_cpu_layer(self.layer_id):
            executor = cache.cpu_executor
            if executor is None:
                # a rank sharing another rank's CPU pool: the pool owner adds this layer's whole slice
                assert cache.shares_cpu_pool, "CPU MoE executor was not initialized"
                return torch.zeros_like(hidden_states)
            return executor.decode(self.layer_id, hidden_states, topk_weights, topk_ids)
        if cache.decode_target == "hybrid":
            return self._decode_hybrid(cache, hidden_states, topk_weights, topk_ids)
        if self.ep_size > 1:
            slots, topk_weights = cache.load_experts_ep(
                self.layer_id,
                topk_ids,
                topk_weights,
                clamp=not self.skips_inactive_slots,
            )
        else:
            slots = cache.load_experts(self.layer_id, topk_ids)
        return self._expert_gemm(
            cache,
            hidden_states,
            topk_weights,
            slots,
            views=cache.pool_bank_views(self.layer_id),
            n=None,
            alphas=cache.alphas_for_slots(self.layer_id),
            is_prefill=False,
        )

    def _decode_hybrid(
        self,
        cache: OffloadMoeCache,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Hybrid decode: GPU computes cache hits + <=K freshly-fetched experts, the CPU
        computes the overflow misses, overlapped, then the partials merge.

        The CPU pool is kicked off (``decode_submit``) before the GPU PCIe fetch + GEMM so
        the CPU overflow GEMV runs concurrently with the GPU work. Capture-safe: the
        routing split runs inside the hybrid ensure kernel and the CPU submit/sync are host nodes.
        Each route is computed exactly once -- CPU-assigned routes reach the GPU as slot -1 with
        weight 0 (a kernel with ``supports_inactive_slots`` skips them without a read; any other reads
        slot 0, whose storage is a payload or the bank's zero fill) and the CPU ids are -1 for
        GPU-assigned routes (the C++ kernel skips id<0).
        """
        executor = cache.cpu_executor
        assert executor is not None or cache.shares_cpu_pool, (
            "CPU MoE executor was not initialized"
        )
        # the kernel reads every route's slot: give the inactive ones slot 0, which holds a
        # complete payload or the bank's zero fill (never uninitialized storage), times weight 0
        # with several quants this holds only because the cache zeroes its staging area after prefill
        clamp = not self.skips_inactive_slots
        gpu_slots, gpu_w, cpu_ids = cache.ensure_experts_hybrid(
            self.layer_id, topk_ids, topk_weights, clamp=clamp
        )
        if self.expert_shard is not None:
            split_check.check_split(self.layer_id, cpu_ids)
        if executor is None:
            # the routes split the same way on every rank; another rank's pool computes the CPU share for this one
            cache.copy_missing()
            return self._expert_gemm(
                cache,
                hidden_states,
                gpu_w,
                gpu_slots,
                views=cache.pool_bank_views(self.layer_id),
                n=None,
                alphas=cache.alphas_for_slots(self.layer_id),
                is_prefill=False,
            )
        pending = executor.decode_submit(
            self.layer_id, hidden_states, topk_weights, cpu_ids
        )

        # Measurement knob: FREETOKEN_HYBRID_OVERLAP=0 syncs the CPU pool *before* the
        # PCIe fetch + GPU GEMM, serializing the two so an A/B isolates the overlap win.
        cpu_routed_early = (
            executor.decode_sync(pending) if not _HYBRID_OVERLAP else None
        )

        cache.copy_missing()
        gpu_routed = self._expert_gemm(
            cache,
            hidden_states,
            gpu_w,
            gpu_slots,
            views=cache.pool_bank_views(self.layer_id),
            n=None,
            alphas=cache.alphas_for_slots(self.layer_id),
            is_prefill=False,
        )
        if not _HYBRID_OVERLAP:
            return gpu_routed + cpu_routed_early
        return executor.decode_sync(pending, add_to=gpu_routed)

    def _prefill_routed(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Prefill movement: stream whole layers -- double-buffered behind the
        previous layer's GEMMs when ``prefill_overlap`` is on, else a synchronous
        ``materialize_layer``. In both, position == expert id, so the routing ids
        pass through unmapped."""
        cache = self.offload_cache
        assert cache is not None
        if (
            0 < hidden_states.shape[0] <= _SMALL_PREFILL_TOKENS
            and cache.decode_target in ("gpu", "hybrid")
            and not cache.has_unpinned_layers
        ):
            # A short extension touches a fraction of each layer's experts, so fetch those. A streamed
            # forward zeroes staging slots this path may register, so no layer streams beside it.
            flat = topk_ids.reshape(-1)
            if self.ep_size > 1:
                valid = flat >= 0
                if not valid.any():
                    return torch.zeros_like(hidden_states)
                uniq, inverse = torch.unique(flat[valid], return_inverse=True)
            else:
                valid = None
                uniq, inverse = torch.unique(flat, return_inverse=True)
            n = int(uniq.numel())
            pool = cache.active_pool_slots(self.layer_id)
            assert pool > 0, f"layer {self.layer_id}'s MoE slot pool has 0 active slots"
            pool_views = cache.pool_bank_views(self.layer_id)
            pool_alphas = cache.alphas_for_slots(self.layer_id)
            if n > pool:
                # Mixed-quant unified caches can allocate a small per-format pool (< num_experts)
                # for a rare layer (e.g. a 1-layer quant group in Unsloth UD-Q4_K_XL). Partition
                # unique routed experts into waves of <= pool slots and sum partial outputs without
                # touching prefill staging buffers or evicting other pools.
                return self._prefill_routed_waves(
                    cache,
                    hidden_states,
                    topk_weights,
                    topk_ids,
                    uniq,
                    inverse,
                    valid,
                    pool,
                    pool_views,
                    pool_alphas,
                )
            slot_ids = self._ensure_unique(cache, topk_ids)
            if 0 < _SMALL_PREFILL_GROUPED_ROUTES <= topk_ids.numel():
                flat_slots = slot_ids.reshape(-1)
                if self.ep_size > 1:
                    valid_slots = (flat >= 0) & (flat_slots >= 0)
                    if not valid_slots.any():
                        return torch.zeros_like(hidden_states)
                    uniq_slots, inv_valid = torch.unique(
                        flat_slots[valid_slots], return_inverse=True
                    )
                    inactive_fill = -1 if self.skips_inactive_slots else 0
                    mapped = torch.full_like(
                        flat_slots, inactive_fill, dtype=torch.int32
                    )
                    mapped[valid_slots] = inv_valid.to(torch.int32)
                else:
                    uniq_slots, inv = torch.unique(flat_slots, return_inverse=True)
                    mapped = inv.to(torch.int32)
                idx = uniq_slots.long()
                pads = cache.bank_pad_bytes(self.layer_id)
                compact_views = tuple(
                    _select_bank_rows(v, idx, pad) for v, pad in zip(pool_views, pads)
                )
                compact_alphas = (
                    None
                    if pool_alphas is None
                    else (
                        pool_alphas[0].index_select(0, idx),
                        pool_alphas[1].index_select(0, idx),
                    )
                )
                return self._expert_gemm(
                    cache,
                    hidden_states,
                    topk_weights,
                    mapped.view_as(topk_ids),
                    views=compact_views,
                    n=int(uniq_slots.numel()),
                    alphas=compact_alphas,
                    is_prefill=True,
                )
            return self._expert_gemm(
                cache,
                hidden_states,
                topk_weights,
                slot_ids,
                views=pool_views,
                n=None,
                alphas=pool_alphas,
                is_prefill=False,
            )
        step = cache.prefill_step(self.layer_id)
        if cache.prefill_overlap:
            views = self._wait_prefill_overlap(cache, step)
            out = self._expert_gemm(
                cache,
                hidden_states,
                topk_weights,
                topk_ids,
                views=views,
                n=self.num_experts,
                alphas=cache.alphas_for_layer(self.layer_id),
                is_prefill=True,
            )
            cache.release_prefill_layer(self.layer_id, step)
            return out
        cache.materialize_layer(self.layer_id)
        cache.copy_missing()
        out = self._expert_gemm(
            cache,
            hidden_states,
            topk_weights,
            topk_ids,
            views=cache.stage_views(self.layer_id, 0),
            n=self.num_experts,
            alphas=cache.alphas_for_layer(self.layer_id),
            is_prefill=True,
        )
        cache.release_prefill_layer(self.layer_id, step)
        return out

    def _admit_unique_ids(
        self, cache: OffloadMoeCache, uniq: torch.Tensor
    ) -> torch.Tensor:
        """Admit a 1D tensor of <= active_pool_slots unique expert ids and return their slot ids."""
        n = int(uniq.numel())
        pool = cache.active_pool_slots(self.layer_id)
        assert n <= pool, (
            f"{n} routed experts exceed layer {self.layer_id}'s {pool}-slot pool"
        )
        admitted = uniq.to(torch.int32).contiguous()
        if cache.cache_policy == "crf":
            # CRF stores forward ClassLRU leases in usage; chunked lru_ensure would overwrite
            # Chunk 0's usage with bare step and let Chunk 1 self-evict Chunk 0's slots mid-layer.
            cache.admit_experts_crf(self.layer_id, admitted)
        else:
            for start in range(0, n, _ENSURE_CHUNK_IDS):
                part = admitted[
                    start : start + _ENSURE_CHUNK_IDS
                ]  # a contiguous view: ensure rewrites it in place
                cache.ensure_experts(self.layer_id, part)
                cache.copy_missing()
        return admitted

    def _prefill_routed_waves(
        self,
        cache: OffloadMoeCache,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        uniq: torch.Tensor,
        inverse: torch.Tensor,
        valid: torch.Tensor | None,
        pool: int,
        pool_views: tuple[torch.Tensor, ...],
        pool_alphas: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> torch.Tensor:
        """Split a small prefill whose unique routed experts exceed this layer's pool into
        <= pool waves and sum each wave's partial MoE output without touching staging buffers."""
        n = int(uniq.numel())
        flat = topk_ids.reshape(-1)
        flat_w = topk_weights.reshape(-1)
        pads = cache.bank_pad_bytes(self.layer_id)
        out: torch.Tensor | None = None
        for start in range(0, n, pool):
            end = min(start + pool, n)
            wave_admitted = self._admit_unique_ids(cache, uniq[start:end])
            in_wave_valid = (inverse >= start) & (inverse < end)
            if valid is None:
                wave_mask = in_wave_valid
            else:
                wave_mask = torch.zeros_like(valid)
                wave_mask[valid] = in_wave_valid
            wave_local_idx = (inverse[in_wave_valid] - start).to(torch.int32)
            wave_weights = torch.where(wave_mask, flat_w, 0.0).view_as(topk_weights)
            wave_active_routes = int(wave_mask.sum().item())
            use_compact = 0 < _SMALL_PREFILL_GROUPED_ROUTES <= wave_active_routes and (
                self.ep_size > 1
                or (not self.has_bias and not self.apply_router_weight_on_input)
            )
            if use_compact:
                idx = wave_admitted.long()
                compact_views = tuple(
                    _select_bank_rows(v, idx, pad) for v, pad in zip(pool_views, pads)
                )
                compact_alphas = (
                    None
                    if pool_alphas is None
                    else (
                        pool_alphas[0].index_select(0, idx),
                        pool_alphas[1].index_select(0, idx),
                    )
                )
                inactive_fill = (
                    -1 if (self.skips_inactive_slots and self.ep_size > 1) else 0
                )
                mapped = torch.full_like(flat, inactive_fill, dtype=torch.int32)
                mapped[wave_mask] = wave_local_idx
                wave_out = self._expert_gemm(
                    cache,
                    hidden_states,
                    wave_weights,
                    mapped.view_as(topk_ids),
                    views=compact_views,
                    n=int(wave_admitted.numel()),
                    alphas=compact_alphas,
                    is_prefill=True,
                )
            else:
                can_skip = self.skips_inactive_slots and (
                    self.ep_size > 1 or cache.decode_target == "hybrid"
                )
                inactive_fill = -1 if can_skip else int(wave_admitted[0].item())
                wave_slots = torch.full_like(flat, inactive_fill, dtype=torch.int32)
                wave_slots[wave_mask] = wave_admitted[wave_local_idx]
                wave_out = self._expert_gemm(
                    cache,
                    hidden_states,
                    wave_weights,
                    wave_slots.view_as(topk_ids),
                    views=pool_views,
                    n=None,
                    alphas=pool_alphas,
                    is_prefill=False,
                )
            out = wave_out if out is None else out + wave_out
        assert out is not None
        return out

    def _ensure_unique(
        self, cache: OffloadMoeCache, topk_ids: torch.Tensor
    ) -> torch.Tensor:
        """Make this layer's routed experts resident and return ``topk_ids`` mapped to slots.

        The LRU kernel is sized for decode: its block is next_pow2(ids) x next_pow2(slots), so a
        prefill's tokens x top_k ids overflow Triton's element limit, and even a block under it
        can fail to launch on a full GPU. It gets the unique ids (at most num_experts) in
        decode-width chunks; each chunk's misses are copied before the next ensure reuses the plan."""
        flat = topk_ids.reshape(-1)
        if self.ep_size > 1:
            valid = flat >= 0
            inactive_fill = -1 if self.skips_inactive_slots else 0
            out = torch.full_like(flat, inactive_fill, dtype=torch.int32)
            if not valid.any():
                return out.view_as(topk_ids)
            uniq, inverse = torch.unique(flat[valid], return_inverse=True)
        else:
            valid = None
            uniq, inverse = torch.unique(flat, return_inverse=True)
        # Each ensure stamps a newer LRU step, so a later chunk evicts the earlier chunks' slots
        # only once every other slot of the layer's pool is gone.
        admitted = self._admit_unique_ids(cache, uniq)
        if valid is not None:
            out[valid] = admitted[inverse]
            return out.view_as(topk_ids)
        return admitted[inverse].view_as(topk_ids)

    def _wait_prefill_overlap(
        self, cache: OffloadMoeCache, step: int
    ) -> tuple[torch.Tensor, ...]:
        """Double-buffer choreography for this layer's overlap prefill: kick off the
        next layer's full-layer H2D copy, then return this layer's bank views (in
        bank registration order; buffer position == expert id, so routing ids pass
        through unmapped). The caller runs ``release_prefill_layer`` after its GEMMs.
        """
        cache.prefetch_prefill_layer(self.layer_id, step)
        cache.prefetch_prefill_layer(cache.next_prefill_layer(step), step + 1)
        return cache.wait_prefill_layer(self.layer_id, step)

    # ------------------------------------------------------------------
    # Kernel dispatch: ``views`` are the bank tensors the movement step produced (in bank registration order) and ``topk_ids`` already index their rows.
    # ------------------------------------------------------------------

    def _expert_gemm(
        self,
        cache: OffloadMoeCache,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        views: tuple[torch.Tensor, ...],
        n: int | None,
        alphas: tuple[torch.Tensor, torch.Tensor] | None,
        is_prefill: bool,
    ) -> torch.Tensor:
        from freetoken.moe.legacy_format import (
            canonical_role,  # legacy_format imports this package
        )

        view = ExpertView(
            {canonical_role(name): t for name, t in zip(cache.bank_schema, views)},
            slots=None if n is not None else topk_ids,
            n=n,
            alphas=alphas,
        )
        return self.quant_method.apply(
            hidden_states,
            topk_weights,
            topk_ids,
            view,
            layer=self,
            is_prefill=is_prefill,
        )


def iter_moe_layers(model) -> Iterator[MoELayer]:
    if isinstance(model, MoELayer):
        yield model
    if not isinstance(model, BaseOP):
        return
    for value in model.__dict__.values():
        if isinstance(value, BaseOP):
            yield from iter_moe_layers(value)
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from iter_moe_layers(item)


def make_moe_layer(
    config: "ModelConfig",
    *,
    layer_id: int | None = None,
    activation: str = "silu",
    renormalize: bool | None = None,
    apply_router_weight_on_input: bool = False,
    num_experts: int | None = None,
    top_k: int | None = None,
    hidden_size: int | None = None,
    intermediate_size: int | None = None,
    resident_cls: type[MoELayer] | None = None,
    offload_cls: "type[OffloadMoELayer] | None" = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    limit: float | None = None,
    interleaved: bool = False,
    has_bias: bool = False,
    quant_config: QuantConfig | None = None,
    prefix: str = "",
    expert_shard: "Interval | tuple[int, int] | None" = None,
    group: "ParallelGroup | None" = None,
) -> MoELayer:
    """Build the experts layer for ``config.moe_strategy`` -- the one construction
    seam between a model and the MoE strategy. ``expert_shard`` overrides
    ``get_parallel().expert_shard`` when given (None reads the active parallel state).

    Picks ``OffloadMoELayer`` for the offload family (offload/cpu/hybrid) and
    ``MoELayer`` otherwise. Geometry defaults come from ``config``; pass overrides
    for models whose fields deviate. ``resident_cls``/``offload_cls`` keep model-specific
    subclasses constructible through the same seam.
    """
    offload = is_offload_moe_strategy(config.moe_strategy)
    layer_cls = (
        (offload_cls or OffloadMoELayer) if offload else (resident_cls or MoELayer)
    )
    kwargs = dict(
        num_experts=num_experts if num_experts is not None else config.num_experts,
        top_k=top_k if top_k is not None else config.num_experts_per_tok,
        hidden_size=hidden_size if hidden_size is not None else config.hidden_size,
        intermediate_size=(
            intermediate_size
            if intermediate_size is not None
            else config.moe_intermediate_size
        ),
        renormalize=renormalize if renormalize is not None else config.norm_topk_prob,
        activation=activation,
        apply_router_weight_on_input=apply_router_weight_on_input,
        alpha=alpha,
        beta=beta,
        limit=limit,
        interleaved=interleaved,
        has_bias=has_bias,
        quant_config=quant_config,
        prefix=prefix,
        layer_id=layer_id,
        moe_ep=getattr(config, "moe_ep", None),
    )
    if offload:
        assert layer_id is not None, "offload MoE backends need the layer_id"
        kwargs["strategy"] = config.moe_strategy
        kwargs["decode_target"] = config.decode_target
    if expert_shard is not None:
        kwargs["expert_shard"] = expert_shard
    if group is not None:
        kwargs["group"] = group
    return layer_cls(**kwargs)
