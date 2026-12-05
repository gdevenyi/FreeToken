from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

from freetoken.core import get_global_ctx
from freetoken.distributed import DistributedCommunicator, get_tp_info
from freetoken.kernel.triton.moe_shared_gate import (
    shared_gate_mul_add,
    shared_gate_sigmoid,
)
from freetoken.layers import LinearRowParallel, silu_and_mul
from freetoken.layers.moe import MoELayer, OffloadMoELayer
from freetoken.models.qwen3_5_moe.moe import Qwen3_5MoE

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
    Inside a captured graph the shared expert runs on a side stream next to the routed experts.

    TP: the offload experts are sharded along the intermediate axis and the bf16 shared expert is
    row-parallel, so both produce partial sums; ``routed + gate * shared`` is linear in them and
    is reduced once (one all-reduce per MoE layer instead of two, keeping PcieAllReduce/PyNCCL
    single-stream and deadlock-free even when shared and routed branches overlap).
    """

    def __init__(
        self, config: ModelConfig, layer_id: int | None = None, *, prefix: str = ""
    ) -> None:
        super().__init__(config, layer_id=layer_id, prefix=prefix)
        self._comm = DistributedCommunicator()
        self._tp_size = get_tp_info().size

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        parts = self.forward_parts(hidden_states)
        if not isinstance(parts, tuple):
            return parts
        routed, shared, gate = parts
        return shared_gate_mul_add(routed, shared, gate)

    def forward_parts(self, hidden_states: torch.Tensor):
        """The epilogue split into parts: the caller may fold mul-add into its own kernel.

        Under TP>1 with offloaded experts and a row-parallel bf16 shared expert, both branches
        produce partial sums, so they are combined before a single all-reduce and returned as a
        materialized tensor (which GatedResidual.combine_norm accepts directly).
        """
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        capturing = (
            hidden_states.is_cuda
            and side_stream_enabled()
            and torch.cuda.is_current_stream_capturing()
        )
        se, ex = self.shared_expert, self.experts
        if (
            self._tp_size > 1
            and isinstance(se.down_proj, LinearRowParallel)
            and getattr(se.down_proj, "bias", None) is None
            and isinstance(ex, MoELayer)
        ):
            is_prefill = get_global_ctx().batch.is_prefill
            is_offload = isinstance(ex, OffloadMoELayer)
            if capturing and not is_prefill:
                # Overlap local partial-sum branches only; single all_reduce stays on main stream.
                main = torch.cuda.current_stream()
                side = side_stream(hidden_states.device)
                side.wait_stream(main)
                routed_input = hidden_states.clone()
                with torch.cuda.stream(side):
                    shared = se.down_proj.quant_method.apply(
                        se.down_proj,
                        silu_and_mul(se.gate_up_proj.forward(hidden_states)),
                    )
                    gate = shared_gate_sigmoid(
                        hidden_states, self.shared_expert_gate.weight.view(-1)
                    )
                router_logits = self._compute_router_logits(routed_input)
                if is_offload:
                    routed = ex.decode_forward(routed_input, router_logits)
                else:
                    routed = ex.forward_local(routed_input, router_logits)
                main.wait_stream(side)
                out = self._comm.all_reduce(shared_gate_mul_add(routed, shared, gate))
                return out.view(num_tokens, hidden_dim)
            router_logits = self._compute_router_logits(hidden_states)
            gate = shared_gate_sigmoid(
                hidden_states, self.shared_expert_gate.weight.view(-1)
            )
            shared = se.down_proj.quant_method.apply(
                se.down_proj, silu_and_mul(se.gate_up_proj.forward(hidden_states))
            )
            if is_offload:
                if is_prefill:
                    routed = ex.prefill_forward(hidden_states, router_logits)
                else:
                    routed = ex.decode_forward(hidden_states, router_logits)
            else:
                routed = ex.forward_local(hidden_states, router_logits)
            out = self._comm.all_reduce(shared_gate_mul_add(routed, shared, gate))
            return out.view(num_tokens, hidden_dim)
        if capturing and self._tp_size == 1:
            main = torch.cuda.current_stream()
            side = side_stream(hidden_states.device)
            side.wait_stream(main)
            routed_input = hidden_states.clone()
            with torch.cuda.stream(side):
                shared = se.forward(hidden_states)
                gate = shared_gate_sigmoid(
                    hidden_states, self.shared_expert_gate.weight.view(-1)
                )
            router_logits = self._compute_router_logits(routed_input)
            routed = ex.forward(hidden_states=routed_input, router_logits=router_logits)
            main.wait_stream(side)
            return (
                routed.view(num_tokens, hidden_dim),
                shared.view(num_tokens, hidden_dim),
                gate,
            )
        router_logits = self._compute_router_logits(hidden_states)
        gate = shared_gate_sigmoid(
            hidden_states, self.shared_expert_gate.weight.view(-1)
        )
        shared = se.forward(hidden_states)
        routed = ex.forward(hidden_states=hidden_states, router_logits=router_logits)
        return (
            routed.view(num_tokens, hidden_dim),
            shared.view(num_tokens, hidden_dim),
            gate,
        )


__all__ = ["Qwen4ExpMoE", "side_stream", "side_stream_enabled", "warm_side_stream"]
