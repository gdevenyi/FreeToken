from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from freetoken.core import get_global_ctx
from freetoken.distributed import ShardSpec, get_tp_info, try_get_parallel
from freetoken.kernel.causal_conv1d import (
    causal_conv1d_decode,
    causal_conv1d_varlen,
    causal_conv1d_verify,
)
from freetoken.layers import BaseOP, GatedRMSNorm, LinearColParallelMerged, LinearOProj
from freetoken.layers.fp8_dynamic import Fp8DynamicColMerged, Fp8DynamicRowParallel
from freetoken.layers.quantization import QuantConfig
from freetoken.utils import div_even, init_logger

logger = init_logger(__name__)

# A decode or verify step of up to this many rows takes the b|a projection inside the recurrence kernel when that
# projection is its own bf16 linear (see GatedDeltaNet._ba_weight_in_kernel). FREETOKEN_GDN_BA_IN_KERNEL=0 launches it.
_BA_IN_KERNEL = os.getenv("FREETOKEN_GDN_BA_IN_KERNEL", "1") != "0"
_BA_IN_KERNEL_MAX_ROWS = 64
_BA_SAID = False  # the b|a fold's one line a process


class _DepthwiseConv1d(BaseOP):
    """Holds the depthwise conv weight ``[conv_dim, 1, K]`` (key ``conv1d.weight``)."""

    def __init__(self, conv_dim: int, kernel: int):
        self.weight = torch.empty(conv_dim, 1, kernel)


class GatedDeltaNet(BaseOP):
    """GatedDeltaNet op using the vendored flash-linear-attention triton kernels
    (``freetoken.kernel.fla``) for the recurrence and a per-request
    recurrent + conv state held in ``ctx.linear_state_pool`` (keyed by ``Req.table_idx``).

    Parameter names match HF (``in_proj_qkv``/``in_proj_z``/``in_proj_b``/``in_proj_a``/
    ``conv1d``/``A_log``/``dt_bias``/``norm``/``out_proj``). Handles prefill (incl. chunked
    continuation) and single-token decode; state is fresh when ``req.cached_len == 0``.

    ``output_gate`` is the gate activation name from ``LinearGatedDeltaGroupConfig``
    ("sigmoid" for Qwen3.8-Flash-Next).
    """

    def __init__(
        self,
        hidden_size,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        conv_kernel_size,
        rms_norm_eps,
        layer_id,
        output_gate: str = "silu",
        *,
        quant_config: QuantConfig | None = None,
        prefix: str = "",
        out_heads_tiled: bool = False,
        dynamic_fp8: bool = False,
        fp8_channel: bool = False,
        int8_dense: bool = False,
    ):
        self.layer_id = layer_id
        self._out_heads_tiled = out_heads_tiled
        # load-time per-tensor FP8 or int8 g32: splits the fusion as a quantized checkpoint does
        self._dynamic_fp8 = dynamic_fp8
        self._int8_dense = int8_dense
        # The fla chunk/decode kernels read+write the recurrent state and the per-chunk h as
        # [V, K] while the LinearStatePool declares it [K, V]; these coincide (and the
        # hybrid-radix snapshot scatter h[h_row]->slot is a plain copy) only when the two head
        # dims are equal. Qwen3.5/3.6/3.8 satisfy this (128/128); guard any future config.
        assert head_k_dim == head_v_dim, (
            f"GatedDeltaNet requires head_k_dim == head_v_dim, got {head_k_dim} != {head_v_dim}"
        )
        self.num_k_heads = num_k_heads
        self.num_v_heads = num_v_heads
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.key_dim = num_k_heads * head_k_dim
        self.value_dim = num_v_heads * head_v_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.conv_kernel_size = conv_kernel_size
        # TP: k heads and their v-head groups split across ranks; the fla kernels take the GQA ratio
        # from the shapes and kvcache.linear_state_pool._linear_local_dims shards the state the same way
        tp = get_tp_info()
        self._local_num_k_heads = div_even(num_k_heads, tp.size, allow_replicate=True)
        self._local_num_v_heads = div_even(num_v_heads, tp.size, allow_replicate=True)
        self._local_key_dim = self._local_num_k_heads * head_k_dim
        self._local_value_dim = self._local_num_v_heads * head_v_dim
        self._local_conv_dim = 2 * self._local_key_dim + self._local_value_dim
        # quantized checkpoints quantize qkv|z (and sometimes b|a, e.g. MXFP8) as separate
        # projections, so the fusion splits into a qkvz GEMM and a ba GEMM with their own schemes
        # (matches sglang / vLLM)
        self._split_in_proj = quant_config is not None and (
            quant_config.scheme_for(f"{prefix}.in_proj_qkvz") is not None
            or quant_config.scheme_for(f"{prefix}.in_proj_ba") is not None
        )

        self._in_proj_split = [
            self._local_conv_dim,
            self._local_value_dim,
            self._local_num_v_heads,
            self._local_num_v_heads,
        ]
        if self._int8_dense:
            from freetoken.layers.int8_g32 import Int8G32ColMerged

            self.in_proj_qkvz = Int8G32ColMerged(
                hidden_size,
                [self.conv_dim, self.value_dim],
                local_output_sizes=[self._local_conv_dim, self._local_value_dim],
            )
            self.in_proj_ba = LinearColParallelMerged(
                hidden_size,
                [num_v_heads, num_v_heads],
                has_bias=False,
                local_output_sizes=[self._local_num_v_heads, self._local_num_v_heads],
            )
        elif self._dynamic_fp8:
            self.in_proj_qkvz = Fp8DynamicColMerged(
                hidden_size,
                [self.conv_dim, self.value_dim],
                local_output_sizes=[self._local_conv_dim, self._local_value_dim],
                channel=fp8_channel,
            )
            self.in_proj_ba = LinearColParallelMerged(
                hidden_size,
                [num_v_heads, num_v_heads],
                has_bias=False,
                local_output_sizes=[self._local_num_v_heads, self._local_num_v_heads],
            )
        elif self._split_in_proj:
            # Keep checkpoint-part output_sizes [conv_dim, value_dim] for quant methods
            # (block-FP8 divisibility & GGUF 2-part types), while ShardSpec splits each
            # q|k|v|z head segment across TP ranks rather than cutting qkv in half.
            self.in_proj_qkvz = LinearColParallelMerged(
                hidden_size,
                [self.conv_dim, self.value_dim],
                has_bias=False,
                local_output_sizes=[self._local_conv_dim, self._local_value_dim],
                shard_segments=(
                    (self.key_dim, self._local_key_dim != self.key_dim),
                    (self.key_dim, self._local_key_dim != self.key_dim),
                    (self.value_dim, self._local_value_dim != self.value_dim),
                    (self.value_dim, self._local_value_dim != self.value_dim),
                ),
                quant_config=quant_config,
                prefix=f"{prefix}.in_proj_qkvz",
            )
            self.in_proj_ba = LinearColParallelMerged(
                hidden_size,
                [num_v_heads, num_v_heads],
                has_bias=False,
                local_output_sizes=[self._local_num_v_heads, self._local_num_v_heads],
                quant_config=quant_config,
                prefix=f"{prefix}.in_proj_ba",
            )
        else:
            # Fused input projection (one GEMM instead of four): qkv | z | b | a.
            self.in_proj = LinearColParallelMerged(
                hidden_size,
                [self.conv_dim, self.value_dim, num_v_heads, num_v_heads],
                has_bias=False,
                local_output_sizes=[
                    self._local_conv_dim,
                    self._local_value_dim,
                    self._local_num_v_heads,
                    self._local_num_v_heads,
                ],
                shard_segments=(
                    (self.key_dim, self._local_key_dim != self.key_dim),
                    (self.key_dim, self._local_key_dim != self.key_dim),
                    (self.value_dim, self._local_value_dim != self.value_dim),
                    (self.value_dim, self._local_value_dim != self.value_dim),
                    (num_v_heads, self._local_num_v_heads != num_v_heads),
                    (num_v_heads, self._local_num_v_heads != num_v_heads),
                ),
                quant_config=quant_config,
                prefix=f"{prefix}.in_proj",
            )
        self._ba_weight: torch.Tensor | None | bool = (
            False  # False until the first decode step decides
        )
        self._ba_off: str | None = None
        self.conv1d = _DepthwiseConv1d(self._local_conv_dim, conv_kernel_size)
        # Recurrence-gating params kept in fp32 (exp/softplus is precision-sensitive,
        # and the fla kernel reads them as fp32) -- matches HF/sglang, and avoids a
        # per-call .float() upcast before the decode kernel. The weight loader exempts
        # *.A_log / *.dt_bias from the model-dtype downcast.
        self.dt_bias = torch.empty(self._local_num_v_heads, dtype=torch.float32)
        self.A_log = torch.empty(self._local_num_v_heads, dtype=torch.float32)
        ps = try_get_parallel()
        if tp.size > 1 and (ps is None or ps.uses_shard_specs):
            self.conv1d.register_shard(
                "weight",
                ShardSpec(
                    0,
                    (
                        (self.key_dim, self._local_key_dim != self.key_dim),
                        (self.key_dim, self._local_key_dim != self.key_dim),
                        (self.value_dim, self._local_value_dim != self.value_dim),
                    ),
                ),
            )
            if self._local_num_v_heads != num_v_heads:
                self.register_shard("dt_bias", ShardSpec(0))
                self.register_shard("A_log", ShardSpec(0))
        self.norm = GatedRMSNorm(head_v_dim, eps=rms_norm_eps, activation=output_gate)
        # row-parallel: it takes this rank's v heads and all-reduces; at TP=1 it is exactly LinearReplicated
        if self._int8_dense:
            from freetoken.layers.int8_g32 import Int8G32RowParallel

            self.out_proj = Int8G32RowParallel(self.value_dim, hidden_size)
        elif self._dynamic_fp8:
            self.out_proj = Fp8DynamicRowParallel(
                self.value_dim, hidden_size, channel=fp8_channel
            )
        else:
            self.out_proj = LinearOProj(
                self.value_dim,
                hidden_size,
                has_bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.out_proj",
            )

    def _gate_params(self, a: torch.Tensor, b: torch.Tensor):
        beta = b.sigmoid()
        g = -self.A_log.exp() * F.softplus(a.float() + self.dt_bias)
        return g, beta

    def _conv_weight(self) -> torch.Tensor:
        return self.conv1d.weight.squeeze(1)  # [conv_dim, kernel] for the fused kernel

    def _conv_prefill(
        self, conv_in, pool, cu_seqlens, cache_indices, has_initial_state
    ) -> torch.Tensor:
        """Varlen causal conv (fused sgl_kernel) with silu; reads/updates each request's
        conv state in place by ``cache_indices`` slot. ``conv_in`` [total, conv_dim].
        ``cu_seqlens`` / ``cache_indices`` / ``has_initial_state`` come from FLAMetadata."""
        li = pool.local_index(self.layer_id)
        x = conv_in.transpose(0, 1).contiguous()  # [conv_dim, total]
        out = causal_conv1d_varlen(
            x,
            self._conv_weight(),
            pool.conv_states[li],
            cu_seqlens,
            cache_indices,
            has_initial_state,
        )
        return out.transpose(0, 1)  # [total, conv_dim]

    def _conv_decode(
        self, conv_in: torch.Tensor, table_idx: torch.Tensor, pool
    ) -> torch.Tensor:
        """Single-token causal conv update (fused sgl_kernel) by ``table_idx`` slot;
        updates conv state in place, no host loop -> CUDA-graph capturable.
        ``conv_in`` [B, conv_dim] -> silu(conv) [B, conv_dim]."""
        li = pool.local_index(self.layer_id)
        return causal_conv1d_decode(
            conv_in, pool.conv_states[li], self._conv_weight(), table_idx
        )

    def _conv_verify(self, conv_in: torch.Tensor, fla, pool) -> torch.Tensor:
        """Causal conv over a verify batch's rows: rolls the live conv state as if every row were accepted and parks each row's window in ``fla.verify_scratch``."""
        li = pool.local_index(self.layer_id)
        total = conv_in.shape[0]
        bs = fla.cu_seqlens.numel() - 1
        # free views both ways: the conv reads any strides and writes token-major output
        x = conv_in.reshape(bs, total // bs, -1).transpose(1, 2)
        out = causal_conv1d_verify(
            x,
            pool.conv_states[li],
            self._conv_weight(),
            fla.cache_indices,
            fla.verify_scratch.conv_window[li],
        )
        return out.transpose(1, 2).reshape(total, -1)

    def _write_track_snapshot(
        self, pool, li: int, conv_in: torch.Tensor, h: torch.Tensor, fla
    ) -> None:
        """Snapshot this layer's recurrent + conv state at the chunk-aligned track boundary
        into a donatable pool slot, on the forward stream (hybrid-radix extra_buffer path).
        When ``fla.track_chunk_per_seq`` is provided, ``chunk_gated_delta_rule_fwd_kernel_h_blockdim64``
        already wrote the exact FP32 recurrent state directly into ``pool.recurrent_states[li]``;
        otherwise (manual test metadata) fall back to copying from ``h``.
        Conv: the last (kernel-1) raw conv-input timesteps ending at the boundary."""
        if fla.track_chunk_per_seq is None:
            rec = pool.recurrent_states[li]
            rec.index_copy_(0, fla.track_dst, h[0, fla.track_h_row].to(rec.dtype))
        cv = pool.conv_states[li]
        # conv_in [total, conv_dim]; gather the (kernel-1) window per tracked req.
        conv_win = (
            conv_in[fla.track_conv_src].transpose(-1, -2).contiguous()
        )  # [nt, conv_dim, K-1]
        cv.index_copy_(0, fla.track_dst, conv_win.to(cv.dtype))

    def _ba_weight_off(self, hidden: int) -> str | None:
        """Why decode cannot take b and a inside the recurrence kernel, or None when it can: a separate b|a linear
        (qkv|z quantized, b|a not) run by torch/triton bf16 without a bias, its weight [2 * _local_num_v_heads, hidden],
        on NVIDIA. Unsplit, b and a come out of the one input GEMM, with no launch of their own to save."""
        if not (self._split_in_proj or self._dynamic_fp8 or self._int8_dense):
            return "b and a come out of the one input projection"
        if not _BA_IN_KERNEL:
            return "FREETOKEN_GDN_BA_IN_KERNEL=0"
        from freetoken.kernel.backend import is_rocm
        from freetoken.layers.quantization.linear.unquantized import TorchLinearKernel

        layer = self.in_proj_ba
        w = layer.weight
        if layer.bias is not None:
            return "the b|a projection has a bias"
        if not isinstance(layer.quant_method.kernel, TorchLinearKernel):
            return f"the b|a projection runs {type(layer.quant_method.kernel).__name__}, not the torch linear"
        if is_rocm():
            return "the GPU is not NVIDIA"
        if not w.is_cuda:
            return f"the b|a weight is on {w.device}"
        if w.dtype != torch.bfloat16:
            return f"the b|a weight is {w.dtype}"
        local_nv = getattr(self, "_local_num_v_heads", self.num_v_heads)
        if tuple(w.shape) != (2 * local_nv, hidden) or not w.is_contiguous():
            return f"the b|a weight is not a contiguous ({2 * local_nv}, {hidden}) matrix (shape {tuple(w.shape)}, strides {w.stride()})"
        return None

    def _ba_weight_in_kernel(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        """The b|a projection's weight when a decode or verify step of ``hidden_states`` takes b and a inside the
        recurrence kernel (bf16 rows of unit inner stride, 1 to 64 of them), else None."""
        global _BA_SAID
        if self._ba_weight is False or (
            self._ba_weight is not None
            and self._ba_weight is not self.in_proj_ba.weight
        ):
            self._ba_off = self._ba_weight_off(hidden_states.shape[1])
            self._ba_weight = self.in_proj_ba.weight if self._ba_off is None else None
        w = self._ba_weight
        steps_off = None
        if hidden_states.dtype != torch.bfloat16:
            steps_off = f"the hidden states are {hidden_states.dtype}"
        elif hidden_states.stride(1) != 1:
            steps_off = "the hidden states' rows are not contiguous"
        if not _BA_SAID:
            _BA_SAID = True
            off = self._ba_off if w is None else steps_off
            if off is None:
                logger.info_rank0(
                    "gdn b|a in the recurrence kernel on decode: on (no b|a launch for decode-sized steps)"
                )
            else:
                logger.info_rank0(
                    f"gdn b|a in the recurrence kernel on decode: off ({off})"
                )
        if w is None or steps_off is not None:
            return None
        rows = hidden_states.shape[0]
        return (
            w
            if 0 < rows <= _BA_IN_KERNEL_MAX_ROWS
            and hidden_states.shape[1] == w.shape[1]
            else None
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        ctx = get_global_ctx()
        batch = ctx.batch
        pool = ctx.linear_state_pool
        total = hidden_states.shape[0]
        dtype = hidden_states.dtype

        # Per-forward GDN metadata (cu_seqlens / cache_indices / continuation flags),
        # built once and shared by all GDN layers. The scheduler/graph set it; build it
        # lazily here (cached on the batch) for direct-op callers (tests).
        fla = batch.fla_metadata
        if fla is None:
            from freetoken.attention.linear import build_fla_metadata

            fla = build_fla_metadata(batch, hidden_states.device, pool)
            batch.fla_metadata = fla

        nk, nv = self._local_num_k_heads, self._local_num_v_heads
        ba_weight = (
            None if batch.is_prefill else self._ba_weight_in_kernel(hidden_states)
        )
        if self._split_in_proj or self._dynamic_fp8 or self._int8_dense:
            qkvz = self.in_proj_qkvz.forward(hidden_states)
            conv_in, z = torch.split(qkvz, self._in_proj_split[:2], dim=-1)
            b = a = (
                None  # the recurrence kernel takes them from hidden_states (ba_weight)
            )
            if ba_weight is None:
                ba = self.in_proj_ba.forward(hidden_states)
                b, a = torch.split(ba, [nv, nv], dim=-1)
        else:
            proj = self.in_proj.forward(hidden_states)
            conv_in, z, b, a = torch.split(proj, self._in_proj_split, dim=-1)
        kd, vd = self._local_key_dim, self._local_value_dim
        z = z.reshape(total, nv, self.head_v_dim)
        li = pool.local_index(self.layer_id)

        if not batch.is_prefill:
            # Fused fla decode kernel: gating + in-kernel l2norm + recurrent update +
            # per-request state read/write-by-index, all in one kernel (no gather/scatter,
            # no clone, no external l2norm). q/k stay at num_k_heads (kernel handles GQA).
            # A verify reads live state (folding any deferred prior verify commit in-kernel),
            # and stashes this step's inputs for deferred/eager commit.
            from freetoken.kernel.fla import fused_sigmoid_gating_delta_rule_update

            verify = batch.phase == "verify"
            if not verify and pool.has_deferred():
                pool.flush_deferred()
            if verify:
                mixed = self._conv_verify(conv_in, fla, pool)
            else:
                mixed = self._conv_decode(
                    conv_in, fla.cache_indices, pool
                )  # [B, conv_dim]
            qf, kf, vf = torch.split(mixed, [kd, kd, vd], dim=-1)
            q = qf.reshape(1, total, nk, self.head_k_dim).to(dtype)
            k = kf.reshape(1, total, nk, self.head_k_dim).to(dtype)
            v = vf.reshape(1, total, nv, self.head_v_dim).to(dtype)
            scratch = fla.verify_scratch if verify else None
            use_deferred = scratch is not None and scratch.deferred_active
            core_out = fused_sigmoid_gating_delta_rule_update(
                A_log=self.A_log,
                a=a,
                dt_bias=self.dt_bias,  # already fp32 (stored fp32)
                softplus_beta=1.0,
                softplus_threshold=20.0,
                q=q,
                k=k,
                v=v,
                b=b,
                initial_state_source=pool.recurrent_states[li],
                initial_state_indices=fla.cache_indices,  # already int32 (built int32 by build_fla_metadata)
                scale=self.head_k_dim**-0.5,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=fla.cu_seqlens,
                disable_state_update=verify,
                input_stash=scratch.input_stash(li) if scratch is not None else None,
                ba_fold=None if ba_weight is None else (hidden_states, ba_weight),
                deferred_meta=scratch.deferred_meta if use_deferred else None,
                write_bank=scratch.write_bank if use_deferred else None,
            )[0]  # [total, num_v, V]
        else:
            from freetoken.kernel.fla import chunk_gated_delta_rule

            if pool.has_deferred():
                pool.flush_deferred()
            mixed = self._conv_prefill(
                conv_in, pool, fla.cu_seqlens, fla.cache_indices, fla.has_initial_state
            )
            # fla chunk handles GQA in-kernel: q/k stay at num_k_heads, v at num_v_heads.
            qf, kf, vf = torch.split(mixed, [kd, kd, vd], dim=-1)
            q = qf.reshape(1, total, nk, self.head_k_dim).to(dtype)
            k = kf.reshape(1, total, nk, self.head_k_dim).to(dtype)
            v = vf.reshape(1, total, nv, self.head_v_dim).to(dtype)
            g, beta = self._gate_params(a, b)
            g = g.reshape(1, total, nv)
            beta = beta.float().reshape(1, total, nv)
            # The chunk kernel reads + writes back initial_state[cache_indices] in place;
            # fresh sequences (cached_len==0) must start from a zeroed slot.
            if fla.fresh_state_indices is not None:
                pool.recurrent_states[li].index_fill_(0, fla.fresh_state_indices, 0.0)
            o, _, h = chunk_gated_delta_rule(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                scale=self.head_k_dim**-0.5,
                initial_state=pool.recurrent_states[li],
                initial_state_indices=fla.cache_indices.to(torch.int32),
                cu_seqlens=fla.cu_seqlens.to(torch.int64),
                head_first=False,
                use_qk_l2norm_in_kernel=True,
                track_chunk_indices=fla.track_chunk_per_seq,
                track_dst_indices=fla.track_dst_per_seq,
            )
            core_out = o[0]  # [total, num_v_heads, head_v_dim]
            if fla.track_dst is not None:
                self._write_track_snapshot(pool, li, conv_in, h, fla)

        core_out = core_out.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)
        out = self.norm.forward(core_out, z).reshape(total, -1)
        if self._out_heads_tiled:
            # grouped value heads (k-head major) -> tiled (k-head minor), the column order of a GGUF ssm_out
            r = nv // nk
            out = (
                out.view(total, nk, r, self.head_v_dim)
                .transpose(1, 2)
                .reshape(total, -1)
            )
        return self.out_proj.forward(out)


__all__ = ["GatedDeltaNet"]
