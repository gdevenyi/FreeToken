"""fp8 e4m3 experts with 128x128 block scales (Triton inline-dequant and vLLM W8A16 Marlin)."""

from __future__ import annotations

import inspect

import torch

from freetoken.env import env_bool
from freetoken.kernel import backend
from freetoken.utils import init_logger

from ..registry import LayerKind, register_method
from ..scheme import FP8_BLOCK as BLOCK
from ..scheme import QuantKind, fp8_block_size
from .base import (
    BankSpec,
    ExpertView,
    MoEConfig,
    MoEKernel,
    MoEMethod,
    fused_piece,
    gated_epilogue_reason,
    limit_or_inf,
)
from .nvfp4 import (
    MARLIN_MAX_SLOTS,
    _import_fused_marlin_moe,
    _marlin_ep_identity_map,
    _marlin_fused_params,
    _sm89_marlin_launch_hints,
)

logger = init_logger(__name__)

FP8 = torch.float8_e4m3fn
_FP8_SCALE_COMPENSATION = {torch.float16: 2.0**8, torch.bfloat16: 2.0**120}


def fp8_moe_marlin_enabled() -> bool:
    """Whether W8A16 Marlin MoE is enabled for FP8 experts (FREETOKEN_FP8_MOE_MARLIN, default 1)."""
    return env_bool("FREETOKEN_FP8_MOE_MARLIN", True)


def _pad_scale(rows: int, cols: int) -> int:
    from freetoken.moe.offload_cache import fp8_block_scale_pad

    return fp8_block_scale_pad(rows, cols)


def _fp8_marlin_symbols_ok() -> bool:
    """Probe the exact vLLM Marlin symbols needed by FP8 MoE pack and forward.

    Degrades gracefully to the Triton inline-dequant backend before any bank is touched
    if vLLM is absent or incompatible.
    """
    try:
        from vllm import _custom_ops as ops
        from vllm.model_executor.layers.quantization.utils.marlin_utils import (  # noqa: F401
            marlin_permute_scales,
        )
        from vllm.scalar_type import scalar_types

        _ = ops.gptq_marlin_repack
        _ = scalar_types.float8_e4m3fn.id
        _import_fused_marlin_moe()
    except Exception as exc:  # noqa: BLE001
        logger.warning_once(
            f"FP8 Marlin MoE backend is installed but unusable ({exc!r}); "
            "falling back to the Triton inline-dequant backend"
        )
        return False
    return True


def _fp8_fold_exponent_bias(
    scales: torch.Tensor, target_dtype: torch.dtype
) -> torch.Tensor:
    """Fold the E4M3 -> BF16/FP16 exponent bias into FP8 scales in FP32 before casting.

    Folding in FP32 (as in SGLang #55578) prevents tiny scales from flushing to zero in
    BF16 prior to multiplying by 2^120 (BF16) or 2^8 (FP16).
    """
    comp = _FP8_SCALE_COMPENSATION.get(target_dtype)
    if comp is None:
        raise ValueError(
            f"FP8 Marlin MoE supports bfloat16/float16 scales, got {target_dtype}"
        )
    folded = (scales.to(torch.float32) * comp).to(target_dtype)
    if not folded.isfinite().all():
        raise ValueError(
            f"FP8 Marlin MoE scales overflow {target_dtype} after folding exponent bias"
        )
    return folded


def _marlin_pack_fp8_proj(
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    size_k: int,
    size_n: int,
    block_n: int | None,
    block_k: int | None,
    scale_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Repack one FP8 expert projection on GPU into vLLM's W8A16 Marlin layout.

    ``weight`` is ``[size_n, size_k]`` ``float8_e4m3fn``.
    ``scale`` is either ``[size_n // block_n, size_k // block_k]`` (128x128 block-FP8) or
    per-row ``[size_n]`` / ``[size_n, 1]`` / scalar ``[1]`` (per-channel / per-tensor FP8).
    Both forms use ``group_size=128`` (``size_k // 128 >= 2`` K-groups) so Marlin applies
    scales in-loop before BF16 MMA and avoids post-K-loop underflow on ``group_blocks=-1``.
    Returns ``(qweight [size_k // 16, size_n * 4] int32, marlin_scales [size_k // 128, size_n] scale_dtype)``.
    """
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        marlin_permute_scales,
    )

    assert weight.dtype == FP8, f"expected float8_e4m3fn weight, got {weight.dtype}"
    assert weight.shape == (size_n, size_k), (tuple(weight.shape), (size_n, size_k))
    assert size_k >= 2 * BLOCK and size_k % BLOCK == 0, (
        f"FP8 Marlin needs size_k >= {2 * BLOCK} and divisible by {BLOCK}, got {size_k}"
    )
    assert size_n % 64 == 0, f"FP8 Marlin requires size_n % 64 == 0, got {size_n}"

    # Pack 4 E4M3 bytes per int32 along K, then transpose to [K // 4, N] for gptq_marlin_repack.
    qweight = weight.contiguous().view(torch.int32).T.contiguous()
    repack_kw = {
        "b_q_weight": qweight,
        "perm": torch.empty(0, dtype=torch.int32, device=weight.device),
        "size_k": size_k,
        "size_n": size_n,
        "num_bits": 8,
    }
    accepted = inspect.signature(ops.gptq_marlin_repack).parameters
    marlin_qw = ops.gptq_marlin_repack(
        **{k: v for k, v in repack_kw.items() if k in accepted}
    )

    groups = size_k // BLOCK
    if block_n is not None and block_k is not None:
        assert block_k == BLOCK, f"expected block_k={BLOCK}, got {block_k}"
        folded = _fp8_fold_exponent_bias(scale, scale_dtype)
        # [N // block_n, K // block_k] -> [K // block_k, N]
        group_scales = (
            folded.T.contiguous()
            .repeat_interleave(block_n, dim=1)[:, :size_n]
            .contiguous()
        )
    else:
        flat = scale.reshape(-1)
        if flat.numel() == 1:
            row_scale = flat.expand(size_n)
        elif flat.numel() == size_n:
            row_scale = flat
        else:
            raise ValueError(
                f"FP8 Marlin per-channel scale has {flat.numel()} elements for size_n={size_n}"
            )
        folded = _fp8_fold_exponent_bias(row_scale, scale_dtype)
        # Repeat along K // 128 groups so scales apply in-loop (group_blocks=8, no BF16 underflow).
        group_scales = folded.unsqueeze(0).expand(groups, size_n).contiguous()

    marlin_s = marlin_permute_scales(
        s=group_scales, size_k=size_k, size_n=size_n, group_size=BLOCK
    )
    return marlin_qw, marlin_s


def marlin_fused_experts_fp8(
    hidden_states: torch.Tensor,
    gate_up_q: torch.Tensor,
    gate_up_s: torch.Tensor,
    down_q: torch.Tensor,
    down_s: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: str,
    apply_router_weight_on_input: bool,
    *,
    ep_size: int = 1,
) -> torch.Tensor:
    """W8A16 Marlin fused MoE over FP8-E4M3 Marlin-tiled banks (exact FP32-acc BF16 MMA on sm_89).

    Supports both TP=1 and EP>1 (inactive ``-1`` slots remapped via ``expert_map``).
    CUDA-graph safe: device-side only, zero host syncs.
    """
    from vllm.scalar_type import scalar_types

    assert activation == "silu", "Marlin FP8 backend supports gated silu only"
    fused_marlin_moe = _import_fused_marlin_moe()
    accepted = _marlin_fused_params()
    act_arg: object = activation
    if "gating_output" not in accepted:
        try:
            from vllm.model_executor.layers.fused_moe.activation import MoEActivation

            act_arg = MoEActivation.SILU
        except ImportError:
            pass
    local_e = gate_up_q.size(0)
    use_ep = ep_size > 1
    if use_ep:
        dev_idx = (
            torch.cuda.current_device()
            if topk_ids.device.index is None
            else int(topk_ids.device.index)
        )
        expert_map = _marlin_ep_identity_map(dev_idx, local_e, ep_size)
        call_ids = torch.where(topk_ids >= 0, topk_ids, local_e)
        global_e = local_e * ep_size
    else:
        expert_map = None
        call_ids = topk_ids
        global_e = local_e
    kwargs = {
        "topk_weights": topk_weights,
        "topk_ids": call_ids,
        "quant_type_id": scalar_types.float8_e4m3fn.id,
        "apply_router_weight_on_input": apply_router_weight_on_input,
        "global_num_experts": global_e,
        "activation": act_arg,
        "global_scale1": None,
        "global_scale2": None,
    }
    if expert_map is not None:
        kwargs["expert_map"] = expert_map
    if "gating_output" in accepted:
        kwargs["gating_output"] = None
    kwargs.update(
        _sm89_marlin_launch_hints(hidden_states, gate_up_q, topk_ids.shape[1], accepted)
    )
    return fused_marlin_moe(
        hidden_states.contiguous(),
        gate_up_q,
        down_q,
        None,  # bias1
        None,  # bias2
        gate_up_s,
        down_s,
        **kwargs,
    )


class MarlinFp8BlockMoEKernel(MoEKernel):
    """vLLM's W8A16 fused Marlin MoE over 128x128 block-FP8 banks.

    Unlocks exact FP32-accumulate BF16 tensor cores on sm_89 (avoiding Ada's 14-bit FP8 MMA
    truncation) for Qwen4-35B-A3B-FP8 and similar block-FP8 MoE checkpoints.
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
        if cfg.scheme is not None and fp8_block_size(cfg.scheme) != BLOCK:
            return (
                f"Marlin FP8 block MoE kernel serves {BLOCK}x{BLOCK} expert blocks only"
            )
        if cfg.dtype not in (torch.bfloat16, torch.float16):
            return (
                f"Marlin FP8 MoE requires bfloat16/float16 activations, got {cfg.dtype}"
            )
        if (
            cfg.local_intermediate < 2 * BLOCK
            or cfg.hidden < 2 * BLOCK
            or cfg.local_intermediate % BLOCK != 0
            or cfg.hidden % BLOCK != 0
        ):
            return (
                f"Marlin FP8 MoE needs local intermediate ({cfg.local_intermediate}) "
                f"and hidden ({cfg.hidden}) >= {2 * BLOCK} and divisible by {BLOCK}"
            )
        if not _fp8_marlin_symbols_ok():
            return "vLLM FP8 Marlin donor symbols are unusable"
        if cfg.ep_size > 1 and "expert_map" not in _marlin_fused_params():
            return "installed vLLM fused_marlin_moe lacks expert_map for --moe-ep; use triton"
        return None

    def worth_it(self, cfg: MoEConfig) -> bool:
        return (8, 0) <= backend.device_capability() < (10, 0)

    def shard_alignment(self, cfg: MoEConfig) -> int:
        # Marlin FP8 block scales and local_intermediate require whole 128-wide blocks.
        return BLOCK

    def layout(self, cfg: MoEConfig) -> dict[str, BankSpec]:
        i, h = cfg.local_intermediate, cfg.hidden
        scale_dtype = (
            cfg.dtype
            if cfg.dtype in (torch.bfloat16, torch.float16)
            else torch.bfloat16
        )
        return {
            "gate_up": BankSpec((h // 16, 8 * i), torch.int32),
            "gate_up_scale": BankSpec((h // BLOCK, 2 * i), scale_dtype),
            "down": BankSpec((i // 16, 4 * h), torch.int32),
            "down_scale": BankSpec((i // BLOCK, h), scale_dtype),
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
        gus = fused_piece(pieces, "gate_up_scale")
        dn = pieces["down"]
        dns = pieces["down_scale"]
        e = gu.shape[0]
        for k in range(e):
            qw, sc = _marlin_pack_fp8_proj(
                gu[k].to(device),
                gus[k].to(device),
                size_k=h,
                size_n=2 * i,
                block_n=BLOCK,
                block_k=BLOCK,
                scale_dtype=scale_dtype,
            )
            out["gate_up"][k].copy_(qw)
            out["gate_up_scale"][k].copy_(sc)
            qw, sc = _marlin_pack_fp8_proj(
                dn[k].to(device),
                dns[k].to(device),
                size_k=i,
                size_n=h,
                block_n=BLOCK,
                block_k=BLOCK,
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


class TritonFp8BlockMoEKernel(MoEKernel):
    name = "triton"
    cpu_format = "fp8_block"
    supports_inactive_slots = True
    shards = True

    def unusable_reason(self, cfg: MoEConfig) -> str | None:
        reason = self._common_reject(
            cfg, tp_ok=True, cpu_ok=True, plain_silu_only=False
        )
        if reason:
            return reason
        if cfg.scheme is not None and fp8_block_size(cfg.scheme) != BLOCK:
            return f"fp8 block MoE kernel serves {BLOCK}x{BLOCK} expert blocks only"
        if cfg.local_intermediate % BLOCK != 0 or cfg.hidden % BLOCK != 0:
            return (
                f"fp8 block MoE kernel needs local intermediate ({cfg.local_intermediate}) "
                f"and hidden ({cfg.hidden}) divisible by {BLOCK}"
            )
        reason = gated_epilogue_reason(cfg)
        if reason:
            return f"fp8 block MoE kernel: {reason}"
        if cfg.apply_router_weight_on_input:
            return "fp8 block MoE kernel cannot apply the router weight on the input"
        return None

    def shard_alignment(self, cfg: MoEConfig) -> int:
        # whole scale blocks; the padded scale banks are not byte runs of a wider bank, so no bank_axes
        return BLOCK

    def layout(self, cfg: MoEConfig) -> dict[str, BankSpec]:
        i, h, b = cfg.local_intermediate, cfg.hidden, BLOCK
        return {
            "gate_up": BankSpec((2 * i, h), FP8),
            "gate_up_scale": BankSpec(
                (2 * i // b, _pad_scale(2 * i // b, h // b)), torch.bfloat16
            ),
            "down": BankSpec((h, i), FP8),
            "down_scale": BankSpec(
                (h // b, _pad_scale(h // b, i // b)), torch.bfloat16
            ),
        }

    def pack(self, pieces, cfg: MoEConfig, out):
        out["gate_up"].copy_(fused_piece(pieces, "gate_up"))
        out["down"].copy_(pieces["down"])
        # the scale banks carry 16-byte padding on the last dim
        gs = fused_piece(pieces, "gate_up_scale")
        out["gate_up_scale"][:, :, : gs.shape[2]].copy_(gs)
        ds = pieces["down_scale"]
        out["down_scale"][:, :, : ds.shape[2]].copy_(ds)
        return {}

    def apply(
        self, layer, x, topk_weights, topk_ids, view: ExpertView, *, is_prefill: bool
    ):
        from freetoken.moe.fused_fp8_block import (
            fused_experts_decode_fp8_block,
            fused_experts_fp8_block,
        )

        t = view.tensors
        alpha, limit = float(layer.alpha), limit_or_inf(layer)
        if is_prefill:
            n = view.n if view.n is not None else layer.num_experts
            return fused_experts_fp8_block(
                x,
                t["gate_up"],
                t["gate_up_scale"],
                t["down"],
                t["down_scale"],
                topk_weights,
                topk_ids,
                n,
                layer.activation,
                layer.apply_router_weight_on_input,
                alpha,
                limit,
                has_inactive=getattr(layer, "ep_size", 1) > 1,
            )
        return fused_experts_decode_fp8_block(
            x,
            t["gate_up"],
            t["gate_up_scale"],
            t["down"],
            t["down_scale"],
            topk_weights,
            topk_ids,
            layer.activation,
            layer.apply_router_weight_on_input,
            alpha,
            limit,
        )


@register_method(QuantKind.FP8_BLOCK, LayerKind.MOE)
class Fp8BlockMoEMethod(MoEMethod):
    candidates = (MarlinFp8BlockMoEKernel, TritonFp8BlockMoEKernel)
