from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

from freetoken.core import get_global_ctx
from freetoken.distributed import get_parallel, get_tp_info
from freetoken.kernel.triton.moe_shared_gate import (
    fused_router_enabled,
    fused_topk_ep_shared_gate,
    shared_gate_mul_add,
    shared_gate_sigmoid,
)
from freetoken.layers import LinearRowParallel, silu_and_mul
from freetoken.layers.moe import MoELayer, OffloadMoELayer
from freetoken.models.qwen3_5_moe.moe import Qwen3_5MoE
from freetoken.utils import if_runs_in_parallel, maybe_run_parallel

if TYPE_CHECKING:
    from freetoken.models.config import ModelConfig

_side_streams: dict[int, torch.cuda.Stream] = {}
_warmed_devices: set[int] = set()


def side_stream_enabled() -> bool:
    """Whether captured CUDA graphs overlap independent branches on a side stream (FREETOKEN_SIDE_STREAM=0 disables)."""
    return os.getenv("FREETOKEN_SIDE_STREAM", "1") != "0"


def side_stream(device: torch.device) -> torch.cuda.Stream:
    idx = 0 if device.index is None else int(device.index)
    stream = _side_streams.get(idx)
    if stream is None:
        stream = _side_streams[idx] = torch.cuda.Stream(device=device)
    return stream


def warm_side_stream(device: torch.device) -> None:
    """Create the per-device side stream and initialize its cuBLAS handle + bf16_linear split-K counter eagerly before CUDA graph capture."""
    if device.type != "cuda" or not side_stream_enabled():
        return
    idx = 0 if device.index is None else int(device.index)
    if idx in _warmed_devices:
        return
    from freetoken.kernel.triton.bf16_linear import split_k_counter

    stream = side_stream(device)
    with torch.cuda.stream(stream):
        a = torch.zeros((16, 16), dtype=torch.bfloat16, device=device)
        _ = torch.mm(a, a)
        _ = split_k_counter(device)
    stream.synchronize()
    _warmed_devices.add(idx)


class Qwen4ExpMoE(Qwen3_5MoE):
    """Qwen3_5MoE with the shared-expert gate on triton instead of gemv + sigmoid + mul + add.

    Same weights, same state dict. The gate reduction stays ahead of the routed experts, which may write into ``hidden_states`` in place.
    Inside a captured graph the shared expert runs on a side stream beside the routed experts.

    TP: the offload experts are sharded along the intermediate axis and the bf16 shared expert is
    row-parallel, so both produce partial sums; ``routed + gate * shared`` is linear in them and
    is reduced once (one all-reduce per MoE layer instead of two, keeping PcieAllReduce/PyNCCL
    single-stream and deadlock-free even when shared and routed branches overlap).
    """

    def __init__(
        self, config: ModelConfig, layer_id: int | None = None, *, prefix: str = ""
    ) -> None:
        super().__init__(config, layer_id=layer_id, prefix=prefix)
        self._comm = get_parallel().tp
        self._tp_size = get_tp_info().size
        self._aux_events = (
            (torch.cuda.Event(), torch.cuda.Event())
            if torch.cuda.is_available()
            else (None, None)
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        parts = self.forward_parts(hidden_states)
        if not isinstance(parts, tuple):
            return parts
        routed, shared, gate = parts
        return shared_gate_mul_add(routed, shared, gate)

    def _can_use_fused_router(self, x: torch.Tensor) -> bool:
        """Whether this MoE call can run the fused router + top-k + EP-remap + shared-gate kernel."""
        if not fused_router_enabled() or not x.is_cuda:
            return False
        seg = getattr(self, "shared_expert_gate", None)
        if seg is None or getattr(seg, "bias", None) is not None:
            return False
        w = getattr(seg, "weight", None)
        if not isinstance(w, torch.Tensor) or not w.is_contiguous():
            return False
        ex = getattr(self, "experts", None)
        return (
            isinstance(ex, MoELayer)
            and getattr(ex, "top_k", None) is not None
            and getattr(ex, "ep_size", None) is not None
            and getattr(ex, "num_experts", None) is not None
            and hasattr(ex, "_resident_gemm")
        )

    @staticmethod
    def _run_pre_remapped_routed(
        ex: MoELayer,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        is_prefill: bool,
    ) -> torch.Tensor:
        """Execute routed experts using already-checked, already-EP-remapped routes (no all-reduce)."""
        if isinstance(ex, OffloadMoELayer):
            return (
                ex._prefill_routed(hidden_states, topk_weights, topk_ids)
                if is_prefill
                else ex._decode_routed(hidden_states, topk_weights, topk_ids)
            )
        return ex._resident_gemm(hidden_states, topk_weights, topk_ids)

    def forward_parts(self, hidden_states: torch.Tensor):
        """The epilogue split into parts: the caller may fold mul-add into its own kernel.

        Under TP>1 with offloaded experts and a row-parallel bf16 shared expert, both branches
        produce partial sums, so they are combined before a single all-reduce and returned as a
        materialized tensor (which GatedResidual.mix accepts directly).
        """
        num_tokens, hidden_dim = hidden_states.shape
        x = hidden_states.view(-1, hidden_dim)
        stream = (
            side_stream(x.device) if (x.is_cuda and side_stream_enabled()) else None
        )
        events = getattr(self, "_aux_events", None)
        if stream is not None and (events is None or events[0] is None):
            events = (torch.cuda.Event(), torch.cuda.Event())
            self._aux_events = events
        elif events is None:
            events = (None, None)
        se, ex = self.shared_expert, self.experts
        use_fused = self._can_use_fused_router(x)
        if (
            self._tp_size > 1
            and isinstance(se.down_proj, LinearRowParallel)
            and getattr(se.down_proj, "bias", None) is None
            and isinstance(ex, MoELayer)
        ):
            is_prefill = get_global_ctx().batch.is_prefill
            is_offload = isinstance(ex, OffloadMoELayer)
            tp_stream = None if is_prefill else stream

            if use_fused:
                router_logits = self._compute_router_logits(x)
                topk_weights, topk_ids, gate = fused_topk_ep_shared_gate(
                    x,
                    self.shared_expert_gate.weight.view(-1),
                    router_logits,
                    topk=ex.top_k,
                    renormalize=ex.renormalize,
                    ep_size=ex.ep_size,
                    ep_offset=ex.ep_offset,
                    ep_local=ex.num_experts,
                )
                ex._check_routes(topk_ids, topk_weights)

                def _shared_tp_fused():
                    return se.down_proj.quant_method.apply(
                        se.down_proj,
                        silu_and_mul(se.gate_up_proj.forward(x)),
                    )

                def _routed_tp_fused():
                    y = x.clone() if if_runs_in_parallel(tp_stream) else x
                    return self._run_pre_remapped_routed(
                        ex, y, topk_weights, topk_ids, is_prefill=is_prefill
                    )

                # Overlap local partial-sum branches only; single all_reduce stays on main stream.
                shared, routed = maybe_run_parallel(
                    _shared_tp_fused, _routed_tp_fused, *events, tp_stream
                )
                out = self._comm.all_reduce(shared_gate_mul_add(routed, shared, gate))
                return out.view(num_tokens, hidden_dim)

            def _shared_tp():
                return (
                    se.down_proj.quant_method.apply(
                        se.down_proj,
                        silu_and_mul(se.gate_up_proj.forward(x)),
                    ),
                    shared_gate_sigmoid(x, self.shared_expert_gate.weight.view(-1)),
                )

            def _routed_tp():
                y = x.clone() if if_runs_in_parallel(tp_stream) else x
                router_logits = self._compute_router_logits(y)
                if is_offload:
                    return (
                        ex.prefill_forward(y, router_logits)
                        if is_prefill
                        else ex.decode_forward(y, router_logits)
                    )
                return ex.forward_local(y, router_logits)

            # Overlap local partial-sum branches only; single all_reduce stays on main stream.
            (shared, gate), routed = maybe_run_parallel(
                _shared_tp, _routed_tp, *events, tp_stream
            )
            out = self._comm.all_reduce(shared_gate_mul_add(routed, shared, gate))
            return out.view(num_tokens, hidden_dim)

        tp1_stream = stream if self._tp_size == 1 else None
        if use_fused:
            is_prefill = get_global_ctx().batch.is_prefill
            router_logits = self._compute_router_logits(x)
            topk_weights, topk_ids, gate = fused_topk_ep_shared_gate(
                x,
                self.shared_expert_gate.weight.view(-1),
                router_logits,
                topk=ex.top_k,
                renormalize=ex.renormalize,
                ep_size=ex.ep_size,
                ep_offset=ex.ep_offset,
                ep_local=ex.num_experts,
            )
            ex._check_routes(topk_ids, topk_weights)

            def _shared_fused():
                return se.forward(x)

            def _routed_fused():
                y = x.clone() if if_runs_in_parallel(tp1_stream) else x
                out_local = self._run_pre_remapped_routed(
                    ex, y, topk_weights, topk_ids, is_prefill=is_prefill
                )
                return (
                    ex._maybe_all_reduce(out_local) if self._tp_size > 1 else out_local
                )

            shared, routed = maybe_run_parallel(
                _shared_fused, _routed_fused, *events, tp1_stream
            )
            return (
                routed.view(num_tokens, hidden_dim),
                shared.view(num_tokens, hidden_dim),
                gate,
            )

        def _shared():
            return se.forward(x), shared_gate_sigmoid(
                x, self.shared_expert_gate.weight.view(-1)
            )

        def _routed():
            # in parallel the experts get their own copy: they may write into their input while the shared branch reads x
            y = x.clone() if if_runs_in_parallel(tp1_stream) else x
            return ex.forward(
                hidden_states=y, router_logits=self._compute_router_logits(y)
            )

        (shared, gate), routed = maybe_run_parallel(
            _shared, _routed, *events, tp1_stream
        )
        return (
            routed.view(num_tokens, hidden_dim),
            shared.view(num_tokens, hidden_dim),
            gate,
        )


__all__ = ["Qwen4ExpMoE", "side_stream", "side_stream_enabled", "warm_side_stream"]
