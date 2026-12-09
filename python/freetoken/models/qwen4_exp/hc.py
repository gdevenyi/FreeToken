"""Hyper-connection (gated residual) blocks for Qwen3.8-Flash-Next.

Every layer reads and writes ``hc_count`` residual streams packed as ``R [T, hc_count*hidden]``
(stream outer, hidden inner -- the checkpoint layout). On CUDA a decode mix of up to
``hc_mix.MAX_TOKENS`` rows on bf16 or int8-group weights is two Triton kernels (``kernel/triton/hc_mix.py``); other mixes run the
vendored vLLM Triton kernels (``kernel/triton/hc.py``: grouped_gemma_rmsnorm /
hc_combine_norm / hc_silu / hc_gate_mix / hc_combine) around two GEMMs. The pure-torch chain stays
as the CPU path and as the reference the kernels are diffed against. Both keep fp32 intermediates and cast
back at the store, so they agree to fp32 rounding.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from freetoken.kernel.triton import hc_mix
from freetoken.kernel.triton.hc import (
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_gate_mix,
    hc_silu,
)
from freetoken.kernel.triton.moe_shared_gate import shared_gate_mul_add
from freetoken.layers import BaseOP, LinearReplicated
from freetoken.layers.int8_g32 import Int8G32Replicated
from freetoken.models.config import hc_int8_enabled

if TYPE_CHECKING:
    from freetoken.models.config import ModelConfig


def grouped_plus_one_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, num_groups: int
) -> torch.Tensor:
    """RMSNorm each of ``num_groups`` equal slices of the last dim on its own fp32 statistic, then scale by (1+w)."""
    xf = x.float().unflatten(-1, (num_groups, -1))
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf.flatten(-2) * (1.0 + weight.float())).to(x.dtype)


class GroupedPlusOneRMSNorm(BaseOP):
    """Per-stream RMSNorm of an ``[..., num_groups*group]`` tensor with one weight element per feature.

    HF ``Qwen4ExpTextRMSNorm(dim, group_size)``. The checkpoint weight is zero-centered and is
    loaded RAW: (1+w) is applied at runtime in fp32, never folded into the bf16 weight (the
    vendored Triton kernel does the same). ``ple.py`` reuses this class for norm_key /
    norm_query / norm_conv, so keep it exported.
    """

    def __init__(self, size: int, eps: float, num_groups: int) -> None:
        self.weight = torch.empty(size)
        self.eps = eps
        self.num_groups = num_groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # the kernel is 2D-only, higher-rank callers keep the torch chain
        if x.is_cuda and x.dim() == 2:
            return grouped_gemma_rmsnorm(x, self.weight, self.eps, self.num_groups)
        return grouped_plus_one_rms_norm(x, self.weight, self.eps, self.num_groups)


class GatedResidual(BaseOP):
    """One hyper-connection block: ``mix`` reads the residual streams, ``combine`` writes a block output back.

    API (HF ``Qwen4ExpTextGatedResidual``, formulas at modeling_qwen4_exp.py:959-969)::

        R, x, s = hc.mix(R)       # R [T, hc_count*hidden] -> x [T, hidden], s [T, hc_count] or None
        y       = block(x)        # attention / GDN / MoE, plain [T, hidden] -> [T, hidden]
        R       = hc.combine(R, y, s)

    ``next_hc.mix(R, (y, s))`` applies that combine inside the next mix and returns the combined ``R``.
    ``y`` may also be a gated shared-expert output ``(routed, shared, gate)``, i.e. ``routed + gate[:, None] * shared``.

        Rn      = groupRMSNorm(R) * (1 + hc_norm.weight)        # per hidden-size stream, fp32 stats
        lora, s = input_mix_weight_down_block_inject(Rn)        # merged GEMM: [lowrank | hc_count | pad]
        gate    = input_mix_weight_up(silu(lora / hc_count))
        x       = mean_i(sigmoid(gate_i) * Rn_i)
        R'_i    = R_i + 2*sigmoid(s_i / hc_count) * y

    ``s`` is the RAW inject logit slice of the merged GEMM (pre 2*sigmoid), which is what the
    vendored ``hc_combine`` kernel expects; ``combine`` applies the activation. The merged weight
    is ``[lowrank + hc_count + pad, hc_count*hidden]`` (Qwen3.8: 320 + 4 + 12 = 336 rows), the pad
    rows are zero and their GEMM output is dropped. ``use_combine=False`` is the top-level mixer:
    it owns the unmerged ``input_mix_weight_down``, returns ``s = None`` and has no ``combine``.

    Weight keys (checkpoint names, prefix stripped): ``hc_norm.weight``,
    ``input_mix_weight_down_block_inject.weight`` (loader: concat of
    ``input_mix_weight_down`` [lowrank, hc*hidden], ``block_inject_weight`` [hc_count, hc*hidden]
    and ``pad`` zero rows), ``input_mix_weight_up.weight``. When the checkpoint stores the two parts with different schemes (int8 down
    rows, bf16 inject) they stay two linears, ``input_mix_weight_down`` and ``block_inject_weight`` (``inject_apart``).

    Launch budget on CUDA: a decode ``mix`` with its pending combine is 2 kernels; otherwise ``mix`` is 3 kernels around 2 GEMMs (3 GEMMs with ``inject_apart``) and ``combine`` is 1.
    """

    def __init__(
        self, config: ModelConfig, use_combine: bool = True, *, prefix: str = ""
    ) -> None:
        args = config.qwen4_args
        self.hc_count = args.hc_count
        self.hidden_size = args.hidden_size
        self.lowrank = args.hc_lowrank
        self.use_combine = use_combine
        width = args.ple_state_width
        self.hc_norm = GroupedPlusOneRMSNorm(width, config.rms_norm_eps, self.hc_count)
        from .config import allows_load_time_quant

        hc8_allowed = hc_int8_enabled() and allows_load_time_quant(config, prefix)
        down_name = (
            f"{prefix}.input_mix_weight_down_block_inject"
            if use_combine
            else f"{prefix}.input_mix_weight_down"
        )
        use_hc8_down = hc8_allowed and (
            config.quant is None or config.quant.scheme_for(down_name) is None
        )
        use_hc8_up = hc8_allowed and (
            config.quant is None
            or config.quant.scheme_for(f"{prefix}.input_mix_weight_up") is None
        )
        self.inject_apart = use_combine and inject_apart(config.quant, prefix)
        if self.inject_apart:
            self.pad_size = 0
            self.input_mix_weight_down = LinearReplicated(
                width,
                self.lowrank,
                has_bias=False,
                quant_config=config.quant,
                prefix=f"{prefix}.input_mix_weight_down",
            )
            self.block_inject_weight = LinearReplicated(
                width,
                self.hc_count,
                has_bias=False,
                quant_config=config.quant,
                prefix=f"{prefix}.block_inject_weight",
            )
        elif use_combine:
            # 16-row alignment for the merged skinny GEMM (vLLM hyperconnection.py:98)
            self.pad_size = (-(self.lowrank + self.hc_count)) % 16
            if use_hc8_down:
                self.input_mix_weight_down_block_inject = Int8G32Replicated(
                    width,
                    self.lowrank + self.hc_count + self.pad_size,
                    output_sizes=[self.lowrank, self.hc_count + self.pad_size],
                )
            else:
                self.input_mix_weight_down_block_inject = LinearReplicated(
                    width,
                    self.lowrank + self.hc_count + self.pad_size,
                    has_bias=False,
                    output_sizes=[self.lowrank, self.hc_count + self.pad_size],
                    quant_config=config.quant,
                    prefix=f"{prefix}.input_mix_weight_down_block_inject",
                )
        else:
            self.pad_size = 0
            if use_hc8_down:
                self.input_mix_weight_down = Int8G32Replicated(width, self.lowrank)
            else:
                self.input_mix_weight_down = LinearReplicated(
                    width,
                    self.lowrank,
                    has_bias=False,
                    quant_config=config.quant,
                    prefix=f"{prefix}.input_mix_weight_down",
                )
        if use_hc8_up:
            self.input_mix_weight_up = Int8G32Replicated(self.lowrank, width)
        else:
            self.input_mix_weight_up = LinearReplicated(
                self.lowrank,
                width,
                has_bias=False,
                quant_config=config.quant,
                prefix=f"{prefix}.input_mix_weight_up",
            )

    def _down(self, rn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run the down GEMM and split off the raw inject logits; the pad columns are dropped."""
        if not self.use_combine:
            return self.input_mix_weight_down.forward(rn), None
        if self.inject_apart:
            return (
                self.input_mix_weight_down.forward(rn),
                self.block_inject_weight.forward(rn),
            )
        down = self.input_mix_weight_down_block_inject.forward(rn)
        # both slices keep unit inner stride, so the kernels read them without a copy
        return down[:, : self.lowrank], down[
            :, self.lowrank : self.lowrank + self.hc_count
        ]

    def mix_weights(self) -> dict[str, torch.Tensor | None] | None:
        """The down rows (lora, then inject) and up rows ``hc_mix`` reads, with their int8 scales; None when they are stored otherwise."""
        if not hasattr(self, "_fused"):
            self._fused = None
            fused = self.use_combine and not self.inject_apart
            down = (
                self.input_mix_weight_down_block_inject
                if fused
                else self.input_mix_weight_down
            )
            w_down = mix_rows(down, self.lowrank + (self.hc_count if fused else 0))
            w_up = mix_rows(self.input_mix_weight_up, self.hc_count * self.hidden_size)
            w_inject = (
                mix_rows(self.block_inject_weight, self.hc_count)
                if self.inject_apart
                else (None, None)
            )
            if (
                w_down is not None
                and w_up is not None
                and w_inject is not None
                and w_inject[1] is None
                and hc_mix.supported(self.hidden_size, self.lowrank, self.hc_count)
            ):
                self._fused = dict(
                    w_down=w_down[0],
                    down_scale=w_down[1],
                    w_up=w_up[0],
                    up_scale=w_up[1],
                    w_inject=w_inject[0],
                )
        return self._fused

    def _mix_kernel(self, R: torch.Tensor, pending):
        weights = self.mix_weights()
        if weights is not None and R.shape[0] <= hc_mix.MAX_TOKENS:
            pending_pair, shared = split_shared_output(pending)
            return hc_mix.hc_mix(
                R,
                self.hc_norm.weight,
                eps=self.hc_norm.eps,
                hc=self.hc_count,
                lowrank=self.lowrank,
                pending=pending_pair,
                shared=shared,
                **weights,
            )
        if pending is not None:
            pending_pair, shared = split_shared_output(pending)
            R, rn = hc_combine_norm(
                R,
                pending_pair[0],
                pending_pair[1],
                self.hc_norm.weight,
                self.hc_norm.eps,
                self.hc_count,
                shared=shared[0] if shared is not None else None,
                gate=shared[1] if shared is not None else None,
            )
        else:
            rn = grouped_gemma_rmsnorm(
                R, self.hc_norm.weight, self.hc_norm.eps, self.hc_count
            )
        lora, s = self._down(rn)
        gate = self.input_mix_weight_up.forward(hc_silu(lora, self.hc_count))
        return R, hc_gate_mix(rn, gate, self.hc_count), s

    def _mix_torch(
        self, R: torch.Tensor, rn: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if rn is None:
            rn = grouped_plus_one_rms_norm(
                R, self.hc_norm.weight, self.hc_norm.eps, self.hc_count
            )
        lora, s = self._down(rn)
        lora = F.silu(lora.float() / self.hc_count)
        gate = self.input_mix_weight_up.forward(lora.to(R.dtype))
        mixed = torch.sigmoid(gate.float()).unflatten(
            -1, (self.hc_count, self.hidden_size)
        )
        mixed = mixed * rn.float().unflatten(-1, (self.hc_count, self.hidden_size))
        return mixed.mean(-2).to(R.dtype), s

    def _combine_torch(
        self, R: torch.Tensor, y: torch.Tensor, s: torch.Tensor
    ) -> torch.Tensor:
        inject = 2.0 * torch.sigmoid(s.float() / self.hc_count)
        out = R.float().unflatten(-1, (self.hc_count, self.hidden_size))
        out = out + y.float().unsqueeze(-2) * inject.unsqueeze(-1)
        return out.flatten(-2).to(R.dtype)

    def mix(
        self, R: torch.Tensor, pending: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Apply the ``pending`` ``(y, s)`` combine of the block before, then return ``(R, x, s)``: the residual, the block input ``x [T, hidden]`` and the inject logits ``s [T, hc_count]`` (None if no combine)."""
        if R.is_cuda:
            return self._mix_kernel(R, pending)
        if pending is not None:
            R = self._combine_torch(R, dense_output(pending[0]), pending[1])
        return (R, *self._mix_torch(R))

    def combine(
        self, R: torch.Tensor, y: torch.Tensor, s: torch.Tensor
    ) -> torch.Tensor:
        """Inject the block output ``y [T, hidden]`` back into every stream of ``R``."""
        y = dense_output(y)
        if R.is_cuda:
            return hc_combine(R, y, s, self.hc_count)
        return self._combine_torch(R, y, s)

    def combine_norm(
        self,
        R: torch.Tensor,
        y: torch.Tensor | tuple,
        s: torch.Tensor,
        next_block: GatedResidual,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """combine() fused with ``next_block``'s hc_norm; returns (R', Rn'). CPU keeps the split path (Rn' = None).

        ``y`` may be an (routed, shared, gate) epilogue tuple: the shared-expert gate
        mul-add is then folded into the fused kernel, bit-exact vs the split path."""
        gated = isinstance(y, tuple)
        if not R.is_cuda:
            return self.combine(R, self._epilogue(y), s), None
        if gated:
            routed, shared, gate = y
            return hc_combine_norm(
                R,
                routed,
                s,
                next_block.hc_norm.weight,
                next_block.hc_norm.eps,
                self.hc_count,
                shared=shared,
                gate=gate,
            )
        return hc_combine_norm(
            R, y, s, next_block.hc_norm.weight, next_block.hc_norm.eps, self.hc_count
        )

    @staticmethod
    def _epilogue(y: torch.Tensor | tuple) -> torch.Tensor:
        """Materialize an (routed, shared, gate) tuple with the standalone epilogue."""
        if not isinstance(y, tuple):
            return y
        from freetoken.kernel.triton.moe_shared_gate import shared_gate_mul_add

        routed, shared, gate = y
        if not routed.is_cuda:
            return (routed.float() + gate[:, None] * shared.float()).to(routed.dtype)
        return shared_gate_mul_add(routed, shared, gate)


def dense_output(y):
    """A block output as one tensor: a gated shared-expert output ``(routed, shared, gate)`` is summed."""
    if not isinstance(y, tuple):
        return y
    routed, shared, gate = y
    if routed.is_cuda:
        return shared_gate_mul_add(routed, shared, gate)
    return (routed.float() + gate.float().unsqueeze(-1) * shared.float()).to(
        routed.dtype
    )


def split_shared_output(pending):
    """``pending`` with a gated shared-expert output ``((routed, shared, gate), s)`` split into ``(routed, s), (shared, gate)``."""
    if pending is None or not isinstance(pending[0], tuple):
        return pending, None
    (routed, y_shared, gate), s = pending
    return (routed, s), (y_shared, gate)


def inject_apart(quant, prefix: str) -> bool:
    """Whether a layer's HC keeps ``input_mix_weight_down`` and ``block_inject_weight`` as two linears: its quant config gives them schemes one linear cannot hold."""
    if quant is None:
        return False
    return quant.scheme_for(f"{prefix}.input_mix_weight_down") != quant.scheme_for(
        f"{prefix}.block_inject_weight"
    )


def mix_rows(
    linear: LinearReplicated, n: int
) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    """The first ``n`` output rows of a projection without bias as ``(bf16 rows, None)`` or ``(int8 rows, bf16 group scales)``, else None."""
    from freetoken.layers.quantization.ggml_types import segment_param
    from freetoken.layers.quantization.linear.gguf import GGUFLinearMethod
    from freetoken.layers.quantization.linear.int8_group import Int8GroupLinearMethod
    from freetoken.layers.quantization.linear.unquantized import UnquantizedLinearMethod

    method = getattr(linear, "quant_method", None)
    if getattr(linear, "bias", None) is not None:
        return None
    if isinstance(method, Int8GroupLinearMethod):
        w, scale = linear.weight[:n], linear.weight_scale[:n]
        return (w, scale) if w.stride(1) == 1 and scale.stride(1) == 1 else None
    w = None
    if isinstance(method, UnquantizedLinearMethod):
        w = linear.weight[:n]
    elif (
        isinstance(method, GGUFLinearMethod)
        and getattr(linear, "ggml_scale", None) is None
    ):
        seg = linear._ggml_segments[0]
        if seg.out_start == 0 and n <= seg.rows:
            w = getattr(linear, segment_param(0))[:n]
    return (
        (w, None)
        if w is not None and w.dtype == torch.bfloat16 and w.stride(1) == 1
        else None
    )


__all__ = [
    "GatedResidual",
    "GroupedPlusOneRMSNorm",
    "grouped_plus_one_rms_norm",
    "inject_apart",
]
