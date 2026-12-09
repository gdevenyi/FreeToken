"""Per-channel / per-tensor FP8 E4M3 MoE experts (Triton inline-dequant W8A16 and vLLM Marlin).

Enables native serving of checkpoints with per-channel or per-tensor FP8 routed experts,
including mixed NVFP4 + per-channel FP8 checkpoints such as
``primitive-ai/Qwen4-35B-A3B-mixed-NVFP4-FP8`` on both TP=1 and EP=2.
"""

from __future__ import annotations

import torch

from freetoken.kernel import backend

from ..registry import LayerKind, register_method
from ..scheme import FP8_BLOCK as MARLIN_GROUP
from ..scheme import QuantKind
from .base import (
    BankSpec,
    ExpertView,
    MoEConfig,
    MoEKernel,
    MoEMethod,
    fused_piece,
    gated_epilogue_reason,
    global_rows,
    limit_or_inf,
)
from .fp8_block import (
    _fp8_marlin_symbols_ok,
    _marlin_pack_fp8_proj,
    fp8_moe_marlin_enabled,
    marlin_fused_experts_fp8,
)
from .nvfp4 import MARLIN_MAX_SLOTS, _marlin_fused_params
from .shard import COLS, GATE_UP_ROWS, REPLICATE, IntermediateAxis

FP8 = torch.float8_e4m3fn


def _fused_row_scales(pieces: dict[str, torch.Tensor], half_rows: int) -> torch.Tensor:
    """Gate/up per-channel or per-tensor scales -> ``[E, 2 * half_rows]`` fp32."""
    if "gate_up_scale" in pieces:
        return global_rows(pieces["gate_up_scale"], 2 * half_rows)
    return torch.cat(
        [
            global_rows(pieces["gate_scale"], half_rows),
            global_rows(pieces["up_scale"], half_rows),
        ],
        dim=1,
    )


class MarlinFp8TensorMoEKernel(MoEKernel):
    """vLLM's W8A16 fused Marlin MoE for per-channel / per-tensor FP8 experts.

    Broadcasts each output row's scale across ``K // 128`` Marlin groups (``group_size=128``)
    so scales apply in-loop before BF16 MMA (avoiding ``group_blocks=-1`` BF16 underflow).
    """

    name = "marlin"
    max_slots = MARLIN_MAX_SLOTS
    supports_inactive_slots = True

    def unusable_reason(self, cfg: MoEConfig) -> str | None:
        if not fp8_moe_marlin_enabled():
            return "FREETOKEN_FP8_MOE_MARLIN=0 disables FP8 Marlin MoE; use triton"
        if backend.is_rocm():
            return "Marlin is CUDA-only and unavailable on ROCm; use triton"
        if not backend.is_vllm_installed():
            return "vLLM is not installed"
        reason = self._common_reject(
            cfg, tp_ok=(cfg.ep_size > 1), cpu_ok=False, plain_silu_only=True
        )
        if reason:
            return reason
        if cfg.dtype not in (torch.bfloat16, torch.float16):
            return (
                f"Marlin FP8 MoE requires bfloat16/float16 activations, got {cfg.dtype}"
            )
        if (
            cfg.local_intermediate < 2 * MARLIN_GROUP
            or cfg.hidden < 2 * MARLIN_GROUP
            or cfg.local_intermediate % MARLIN_GROUP != 0
            or cfg.hidden % MARLIN_GROUP != 0
        ):
            return (
                f"Marlin FP8 MoE needs local intermediate ({cfg.local_intermediate}) "
                f"and hidden ({cfg.hidden}) >= {2 * MARLIN_GROUP} and divisible by {MARLIN_GROUP}"
            )
        if not _fp8_marlin_symbols_ok():
            return "vLLM FP8 Marlin donor symbols are unusable"
        if cfg.ep_size > 1 and "expert_map" not in _marlin_fused_params():
            return "installed vLLM fused_marlin_moe lacks expert_map for --moe-ep; use triton"
        return None

    def worth_it(self, cfg: MoEConfig) -> bool:
        return (8, 0) <= backend.device_capability() < (10, 0)

    def layout(self, cfg: MoEConfig) -> dict[str, BankSpec]:
        i, h = cfg.local_intermediate, cfg.hidden
        scale_dtype = (
            cfg.dtype
            if cfg.dtype in (torch.bfloat16, torch.float16)
            else torch.bfloat16
        )
        return {
            "gate_up": BankSpec((h // 16, 8 * i), torch.int32),
            "gate_up_scale": BankSpec((h // MARLIN_GROUP, 2 * i), scale_dtype),
            "down": BankSpec((i // 16, 4 * h), torch.int32),
            "down_scale": BankSpec((i // MARLIN_GROUP, h), scale_dtype),
        }

    def pack(self, pieces, cfg: MoEConfig, out):
        i, h = cfg.local_intermediate, cfg.hidden
        scale_dtype = (
            cfg.dtype
            if cfg.dtype in (torch.bfloat16, torch.float16)
            else torch.bfloat16
        )
        device = (
            out["gate_up"].device if out["gate_up"].is_cuda else torch.device("cuda")
        )
        gu = fused_piece(pieces, "gate_up")
        gus = _fused_row_scales(pieces, i)
        dn = pieces["down"]
        dns = global_rows(pieces["down_scale"], h)
        e = gu.shape[0]
        for k in range(e):
            qw, sc = _marlin_pack_fp8_proj(
                gu[k].to(device),
                gus[k].to(device),
                size_k=h,
                size_n=2 * i,
                block_n=None,
                block_k=None,
                scale_dtype=scale_dtype,
            )
            out["gate_up"][k].copy_(qw)
            out["gate_up_scale"][k].copy_(sc)
            qw, sc = _marlin_pack_fp8_proj(
                dn[k].to(device),
                dns[k].to(device),
                size_k=i,
                size_n=h,
                block_n=None,
                block_k=None,
                scale_dtype=scale_dtype,
            )
            out["down"][k].copy_(qw)
            out["down_scale"][k].copy_(sc)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return {}

    def apply(
        self, layer, x, topk_weights, topk_ids, view: ExpertView, *, is_prefill: bool
    ):
        t = view.tensors
        return marlin_fused_experts_fp8(
            x,
            t["gate_up"],
            t["gate_up_scale"],
            t["down"],
            t["down_scale"],
            topk_weights,
            topk_ids,
            layer.activation,
            layer.apply_router_weight_on_input,
            ep_size=int(getattr(layer, "ep_size", 1)),
        )


class TritonFp8TensorMoEKernel(MoEKernel):
    """Inline-dequant W8A16 Triton kernels for per-channel / per-tensor FP8 experts."""

    name = "triton"
    supports_inactive_slots = True
    shards = True

    def unusable_reason(self, cfg: MoEConfig) -> str | None:
        reason = self._common_reject(
            cfg, tp_ok=True, cpu_ok=False, plain_silu_only=False
        )
        if reason:
            return reason
        reason = gated_epilogue_reason(cfg)
        if reason:
            return f"fp8 tensor MoE kernel: {reason}"
        if cfg.apply_router_weight_on_input:
            return "fp8 tensor MoE kernel cannot apply the router weight on the input"
        return None

    def bank_axes(self, cfg: MoEConfig) -> dict[str, IntermediateAxis]:
        return {
            "gate_up": GATE_UP_ROWS,
            "gate_up_scale": GATE_UP_ROWS,
            "down": COLS,
            "down_scale": REPLICATE,
        }

    def layout(self, cfg: MoEConfig) -> dict[str, BankSpec]:
        i, h = cfg.local_intermediate, cfg.hidden
        return {
            "gate_up": BankSpec((2 * i, h), FP8),
            "gate_up_scale": BankSpec((2 * i,), torch.float32),
            "down": BankSpec((h, i), FP8),
            "down_scale": BankSpec((h,), torch.float32),
        }

    def pack(self, pieces, cfg: MoEConfig, out):
        i, h = cfg.local_intermediate, cfg.hidden
        out["gate_up"].copy_(fused_piece(pieces, "gate_up"))
        out["gate_up_scale"].copy_(_fused_row_scales(pieces, i))
        out["down"].copy_(pieces["down"])
        out["down_scale"].copy_(global_rows(pieces["down_scale"], h))
        return {}

    def apply(
        self, layer, x, topk_weights, topk_ids, view: ExpertView, *, is_prefill: bool
    ):
        from freetoken.kernel.triton.fp8_tensor_moe import (
            fused_experts_decode_fp8_tensor,
            fused_experts_fp8_tensor,
        )

        t = view.tensors
        alpha, limit = float(layer.alpha), limit_or_inf(layer)
        ep_size = int(getattr(layer, "ep_size", 1))
        if is_prefill:
            n = view.n if view.n is not None else layer.num_experts
            return fused_experts_fp8_tensor(
                x,
                t["gate_up"],
                t["gate_up_scale"],
                t["down"],
                t["down_scale"],
                topk_weights,
                topk_ids,
                n,
                layer.activation,
                alpha,
                limit,
                has_inactive=ep_size > 1,
            )
        return fused_experts_decode_fp8_tensor(
            x,
            t["gate_up"],
            t["gate_up_scale"],
            t["down"],
            t["down_scale"],
            topk_weights,
            topk_ids,
            layer.activation,
            alpha,
            limit,
        )


@register_method(QuantKind.FP8_TENSOR, LayerKind.MOE)
class Fp8TensorMoEMethod(MoEMethod):
    candidates = (MarlinFp8TensorMoEKernel, TritonFp8TensorMoEKernel)


__all__ = [
    "Fp8TensorMoEMethod",
    "MarlinFp8TensorMoEKernel",
    "TritonFp8TensorMoEKernel",
]
