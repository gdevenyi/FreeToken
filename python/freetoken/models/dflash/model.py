"""DFlash 2 draft (block-diffusion drafter + candidate-path selector), after sglang ``models/dflash.py`` and ``speculative/dflash_worker_v2.py``.

One forward drafts the block ``[bonus, mask x k]`` at positions ``C .. C+k``; the target ``lm_head`` gives top-K candidates per slot and a low-rank selector walks one path through them.
The draft KV holds context rows (target features through ``fc`` and ``hidden_norm``) projected through each layer's K/V weights; the attention is a sliding window, so the KV is a per-request ring.
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass

import torch

from freetoken.distributed import get_parallel, get_tp_info
from freetoken.kernel.backend import is_flashinfer_installed
from freetoken.kernel.triton.dflash import (
    dflash_fused_conv_norm_enabled,
    grouped_conv,
    grouped_conv_residual_norm,
    norm_rope_store,
    ring_attention,
    ring_attention_workspace,
    selector_walk,
)
from freetoken.layers import (
    LinearQKVMerged,
    LinearReplicated,
    LinearRowParallel,
    OPList,
    RMSNorm,
    RMSNormFused,
)
from freetoken.layers.base import BaseOP
from freetoken.layers.int8_g32 import (
    GROUP_SIZE as _INT8_GROUP_SIZE,
)
from freetoken.layers.int8_g32 import (
    Int8G32ColMerged,
    Int8G32Replicated,
    Int8G32RowParallel,
    quantize_int8_g32,
)
from freetoken.layers.quantization import (
    NoQuantConfig,
    QuantConfig,
    QuantKind,
    finalize_quant,
)
from freetoken.models.blocks import GatedMLP
from freetoken.models.gguf.reader import is_gguf_path
from freetoken.utils import cached_load_hf_config, init_logger, torch_dtype

from .config import DFlashDraftConfig, tp_heads
from .draft_head import DFlashCompressedDraftHead
from .gguf import gguf_quant, iter_gguf_weights, kv_context_weights
from .weight import iter_weights

logger = init_logger(__name__)
_DEFAULT_RING_ATTENTION = ring_attention


def use_int8_dflash(config: DFlashDraftConfig) -> bool:
    """Load-time symmetric Int8 group-32 Marlin quantization for safetensors DFlash 2 drafter projections.

    Controlled by ``FREETOKEN_DFLASH_INT8`` (defaults to ``FREETOKEN_INT8_DENSE`` when unset).
    Leaves ``candidate_selector``, ``conv.kernel_projection``, norms, and ``_kv_all`` in BF16.
    """
    raw = os.getenv("FREETOKEN_DFLASH_INT8")
    if raw is None or not raw.strip():
        raw = os.getenv("FREETOKEN_INT8_DENSE", "0")
    if raw.strip().lower() not in ("1", "true", "yes", "on"):
        return False
    local_q, _ = tp_heads(config, get_tp_info().size)
    return (
        config.hidden_size % _INT8_GROUP_SIZE == 0
        and (local_q * config.head_dim) % _INT8_GROUP_SIZE == 0
        and (config.intermediate_size // get_tp_info().size) % _INT8_GROUP_SIZE == 0
    )


@dataclass
class DFlashRing:
    """The draft K/V of one request per table row, position ``p`` at slot ``p % ring_len``, with the attention workspace and rope table for blocks of ``block`` tokens; built by ``DFlash2DraftModel.make_dflash_ring`` and owned by the proposer."""

    k: torch.Tensor  # [layers, rows, ring_len, kv_heads, head_dim]
    v: torch.Tensor
    block: int
    workspace: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    cos_sin: torch.Tensor  # [max_position, head_dim] fp32


class DFlashGroupedConv(BaseOP):
    """Grouped dynamic depthwise 2-tap convolution along the block axis (sglang DFlashGroupedConv)."""

    def __init__(
        self,
        hidden: int,
        taps: int,
        group_size: int,
        *,
        quant_config: QuantConfig,
        prefix: str,
    ) -> None:
        self.taps = taps
        self.group_size = group_size
        self.num_groups = hidden // group_size
        self.base_kernel = torch.empty(2, taps, hidden)
        self.kernel_projection = LinearReplicated(
            hidden,
            2 * taps * self.num_groups,
            has_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.kernel_projection",
        )

    def prepare(self, x: torch.Tensor, block: int) -> tuple[torch.Tensor, torch.Tensor]:
        coef = self.kernel_projection.forward(x).view(
            x.shape[0], 2, self.taps, self.num_groups
        )
        return grouped_conv(
            x, coef[:, 0], self.base_kernel[0], block, self.group_size
        ), coef[:, 1]

    def finish(self, x: torch.Tensor, coef: torch.Tensor, block: int) -> torch.Tensor:
        return grouped_conv(x, coef, self.base_kernel[1], block, self.group_size)

    def finish_residual_norm(
        self,
        x: torch.Tensor,
        coef: torch.Tensor,
        residual: torch.Tensor,
        norm_op: RMSNormFused,
        block: int,
        *,
        write_residual: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused ``conv.finish + residual add + RMSNorm`` in 1 launch (magnitude ``c5e4bed5f``)."""
        return grouped_conv_residual_norm(
            x,
            coef,
            self.base_kernel[1],
            residual,
            norm_op.weight,
            norm_op.eps,
            block,
            self.group_size,
            write_residual=write_residual,
        )


class DFlashAttention(BaseOP):
    def __init__(
        self,
        config: DFlashDraftConfig,
        *,
        quant_config: QuantConfig,
        prefix: str,
        int8_dense: bool = False,
    ) -> None:
        if int8_dense:
            local_q, local_kv = tp_heads(config, get_tp_info().size)
            qkv_sizes = [
                config.num_heads * config.head_dim,
                config.num_kv_heads * config.head_dim,
                config.num_kv_heads * config.head_dim,
            ]
            local_qkv_sizes = [
                local_q * config.head_dim,
                local_kv * config.head_dim,
                local_kv * config.head_dim,
            ]
            self.qkv_proj = Int8G32ColMerged(
                config.hidden_size, qkv_sizes, local_output_sizes=local_qkv_sizes
            )
            self.o_proj = Int8G32RowParallel(
                config.num_heads * config.head_dim, config.hidden_size
            )
        else:
            self.qkv_proj = LinearQKVMerged(
                config.hidden_size,
                config.head_dim,
                config.num_heads,
                config.num_kv_heads,
                has_bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.qkv_proj",
            )
            # the full query width: the layer takes this rank's share itself
            self.o_proj = LinearRowParallel(
                config.num_heads * config.head_dim,
                config.hidden_size,
                has_bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.o_proj",
            )
        self.q_norm = RMSNorm(config.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(config.head_dim, config.rms_norm_eps)


class DFlashDecoderLayer(BaseOP):
    def __init__(
        self,
        config: DFlashDraftConfig,
        *,
        quant_config: QuantConfig,
        prefix: str,
        int8_dense: bool = False,
    ) -> None:
        self.self_attn = DFlashAttention(
            config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
            int8_dense=int8_dense,
        )
        self.mlp = GatedMLP(
            config,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
            int8_dense=int8_dense,
        )
        self.input_layernorm = RMSNormFused(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNormFused(
            config.hidden_size, config.rms_norm_eps
        )
        conv = dict(
            taps=config.conv_kernel_size,
            group_size=config.conv_group_size,
            quant_config=quant_config,
        )
        self.attention_conv = DFlashGroupedConv(
            config.hidden_size, prefix=f"{prefix}.attention_conv", **conv
        )
        self.mlp_conv = DFlashGroupedConv(
            config.hidden_size, prefix=f"{prefix}.mlp_conv", **conv
        )


class DFlashCandidateSelector(BaseOP):
    def __init__(
        self, config: DFlashDraftConfig, *, quant_config: QuantConfig, prefix: str
    ) -> None:
        self.hidden_projection = LinearReplicated(
            config.hidden_size,
            config.selector_rank,
            has_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.hidden_projection",
        )
        self.predecessor_codebook = torch.empty(config.vocab_size, config.selector_rank)
        self.successor_codebook = torch.empty(config.vocab_size, config.selector_rank)

    def sample_path(
        self, candidate_ids, unary_logits, hidden, anchor, temperature, greedy, uniforms
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Walk one path over the ``[bs, k, K]`` candidates: argmax on ``greedy`` rows, else drawn with ``uniforms`` from softmax(scores / temperature); returns the tokens ``[bs, k]`` and the q each was drawn from ``[bs, k, K]``."""
        return selector_walk(
            candidate_ids,
            unary_logits,
            self.hidden_projection.forward(hidden),
            anchor,
            self.predecessor_codebook,
            self.successor_codebook,
            temperature,
            greedy,
            uniforms,
        )


class DFlash2DraftModel(BaseOP):
    """DFlash 2 weights and compute; the proposer owns the ring, batching and the verify."""

    def __init__(
        self,
        config: DFlashDraftConfig,
        target_model,
        quant_config: QuantConfig,
        *,
        int8_dense: bool = False,
    ) -> None:
        self.config = config
        self._int8_dense = int8_dense
        # this rank's heads: the ring, the q rows and the attention scratch hold these
        self.num_local_heads, self.num_local_kv_heads = tp_heads(
            config, get_tp_info().size
        )
        hidden, taps = config.hidden_size, len(config.target_layer_ids)
        if int8_dense:
            self.fc = Int8G32Replicated(taps * hidden, hidden)
        else:
            self.fc = LinearReplicated(
                taps * hidden,
                hidden,
                has_bias=False,
                quant_config=quant_config,
                prefix="fc",
            )
        self.hidden_norm = RMSNorm(hidden, config.rms_norm_eps)
        self.layers = OPList(
            [
                DFlashDecoderLayer(
                    config,
                    quant_config=quant_config,
                    prefix=f"layers.{i}",
                    int8_dense=int8_dense,
                )
                for i in range(config.num_layers)
            ]
        )
        self.norm = RMSNormFused(hidden, config.rms_norm_eps)
        self.candidate_selector = DFlashCandidateSelector(
            config, quant_config=quant_config, prefix="candidate_selector"
        )
        # the target's own modules; underscore names keep them out of this module's state dict
        self._embed_tokens = target_model.model.embed_tokens
        self._lm_head = target_model.lm_head
        self._draft_head: DFlashCompressedDraftHead | None = None
        self._comm = get_parallel().tp
        if is_flashinfer_installed():
            from flashinfer import top_k

            self._top_k = functools.partial(top_k, sorted=True, deterministic=True)
        else:
            self._top_k = functools.partial(torch.topk, dim=-1)

    @classmethod
    def load(
        cls,
        config: DFlashDraftConfig,
        target_model,
        model_path: str,
        device: torch.device,
        dtype: torch.dtype,
    ) -> DFlash2DraftModel:
        gguf = is_gguf_path(model_path)
        if gguf and get_tp_info().size > 1:
            # iter_gguf_weights and kv_context_weights read every head; only the safetensors path shards per rank
            raise ValueError(
                f"{model_path}: GGUF DFlash drafts load at --tp-size 1 only; use the safetensors draft at TP > 1"
            )
        if gguf:
            quant, weights = (
                gguf_quant(model_path),
                iter_gguf_weights(model_path, device),
            )
        else:
            # the draft's own quant config, not the target's: the context projection below reads raw weights
            quant = QuantConfig.from_hf(cached_load_hf_config(model_path))
            if not isinstance(quant, NoQuantConfig):
                raise ValueError(
                    f"{model_path}: quantized safetensors DFlash drafts are not supported; use the GGUF release, whose packed ggml types load natively"
                )
            weights = iter_weights(model_path, device)
        if get_tp_info().size > 1 and config.vocab_size > 2**24:
            raise ValueError(
                f"{model_path}: at TP > 1 the candidate gather carries token ids as fp32, exact only up to 2**24, not vocab {config.vocab_size}"
            )
        int8_dense = (
            (not gguf) and isinstance(quant, NoQuantConfig) and use_int8_dflash(config)
        )
        with torch.device("meta"), torch_dtype(dtype):
            draft = cls(config, target_model, quant, int8_dense=int8_dense)
        expected = draft.state_dict()
        float_qkv = (not int8_dense) and all(
            layer.self_attn.qkv_proj.quant_method.kind is QuantKind.NONE
            for layer in draft.layers.op_list
        )
        # all layers' q|k|v weights in one tensor: each layer uses its own slice, the context projection the K/V rows of every layer; a quantized GGUF fuses q|k|v at the file's ggml types, so only a float qkv shares the buffer
        qkv = (
            torch.empty(
                config.num_layers,
                *expected["layers.0.self_attn.qkv_proj.weight"].shape,
                dtype=dtype,
                device=device,
            )
            if float_qkv
            else None
        )
        qkv_slices = (
            {}
            if qkv is None
            else {f"layers.{i}.self_attn.qkv_proj.weight": w for i, w in enumerate(qkv)}
        )
        kv_all_int8: list[torch.Tensor | None] | None = (
            [None] * config.num_layers if int8_dense else None
        )
        q_rows = draft.num_local_heads * config.head_dim
        loaded = {}
        for name, tensor in weights:
            if name not in expected:
                raise ValueError(f"{model_path}: unexpected DFlash tensor {name!r}")
            if tensor.shape != expected[name].shape:
                raise ValueError(
                    f"{model_path}: {name} is {tuple(tensor.shape)}, expected {tuple(expected[name].shape)}"
                )
            scale_name = f"{name[:-6]}weight_scale" if name.endswith(".weight") else ""
            if (
                int8_dense
                and expected[name].dtype == torch.int8
                and scale_name in expected
            ):
                w_dev = tensor.to(device=device, dtype=dtype)
                if kv_all_int8 is not None and name.endswith(
                    ".self_attn.qkv_proj.weight"
                ):
                    layer_idx = int(name.split(".")[1])
                    kv_all_int8[layer_idx] = w_dev[q_rows:].contiguous()
                qw, qs = quantize_int8_g32(w_dev)
                loaded[name] = qw
                loaded[scale_name] = qs
                continue
            dst = qkv_slices.get(name)
            loaded[name] = (
                tensor.to(device=device, dtype=expected[name].dtype)
                if dst is None
                else dst.copy_(tensor)
            )
        if missing := sorted(set(expected) - set(loaded)):
            raise ValueError(f"{model_path}: DFlash tensors missing: {missing}")
        draft.load_state_dict(loaded)
        # not the root: it reaches the target's embedding and head, which the target finalized already
        for op in (draft.fc, draft.layers, draft.candidate_selector):
            finalize_quant(op)
        if int8_dense:
            logger.info_rank0(
                "DFlash 2 draft: load-time Int8G32 Marlin quantization active (fc, qkv/o, gate_up/down; selector/conv/norms BF16)"
            )
        layers = draft.layers.op_list
        if float_qkv:
            draft._kv_all = qkv[:, q_rows:]
        elif kv_all_int8 is not None:
            draft._kv_all = torch.stack(kv_all_int8, dim=0).contiguous()
        else:
            draft._kv_all = kv_context_weights(model_path, config, device, dtype)
        draft._k_norms = torch.stack(
            [layer.self_attn.k_norm.weight for layer in layers]
        ).contiguous()
        draft._mask_embedding = draft._embed_tokens.forward(
            torch.tensor([config.mask_token_id], device=device)
        )[0]
        draft._draft_head = DFlashCompressedDraftHead.build_from_lm_head(
            draft._lm_head,
            dtype=dtype,
            comm=draft._comm if draft._lm_head.tp_size > 1 else None,
        )
        return draft

    def make_dflash_ring(
        self,
        max_rows: int,
        block: int,
        ring_len: int,
        max_position: int,
        device: torch.device,
    ) -> DFlashRing:
        """A zeroed ring of ``ring_len`` positions for ``max_rows`` table rows, drafting blocks of ``block`` tokens at positions below ``max_position``."""
        c = self.config
        assert ring_len >= c.window + block, (
            f"a ring of {ring_len} cannot hold the window {c.window} plus the block {block}"
        )
        k = torch.zeros(
            c.num_layers,
            max_rows,
            ring_len,
            self.num_local_kv_heads,
            c.head_dim,
            dtype=self._kv_all.dtype,
            device=device,
        )
        workspace = ring_attention_workspace(
            max_rows,
            block,
            self.num_local_heads,
            self.num_local_kv_heads,
            c.head_dim,
            ring_len,
            device,
        )
        # not the cached get_rope: max_position follows the page table, so each rebuild would cache one more table
        inv_freq = 1.0 / (
            c.rope_theta
            ** (
                torch.arange(0, c.head_dim, 2, dtype=torch.float, device=device)
                / c.head_dim
            )
        )
        freqs = (
            torch.arange(max_position, dtype=torch.float, device=device)[:, None]
            * inv_freq[None, :]
        )
        return DFlashRing(
            k,
            torch.zeros_like(k),
            block,
            workspace,
            torch.cat((freqs.cos(), freqs.sin()), dim=-1),
        )

    # ---------------------------------------------------------------- context KV

    def context_rows(self, features: torch.Tensor) -> torch.Tensor:
        """Captured target features ``[n, taps*hidden]`` -> the context rows ``[n, hidden]`` the ring and the window hold."""
        return self.hidden_norm.forward(self.fc.forward(features))

    def store_context(
        self,
        ctx: torch.Tensor,
        positions: torch.Tensor,
        rows: torch.Tensor,
        dflash_ring: DFlashRing,
    ) -> None:
        """Every layer's K/V of the context rows into the ring rows ``rows`` at ``positions``, which must be distinct modulo the ring within one call."""
        c, n = self.config, ctx.shape[0]
        kv = torch.empty(
            n, c.num_layers, self._kv_all.shape[1], dtype=ctx.dtype, device=ctx.device
        )
        torch.bmm(
            ctx.expand(c.num_layers, *ctx.shape),
            self._kv_all.transpose(1, 2),
            out=kv.transpose(0, 1),
        )
        norm_rope_store(
            kv.view(n, -1),
            num_layers=c.num_layers,
            num_q_heads=0,
            q_out=None,
            q_norm=None,
            k_norms=self._k_norms,
            cos_sin=dflash_ring.cos_sin,
            positions=positions,
            rows=rows,
            ring_k=dflash_ring.k,
            ring_v=dflash_ring.v,
            layer0=0,
            eps=c.rms_norm_eps,
        )

    # ---------------------------------------------------------------- block draft

    def forward_block(
        self,
        bonus: torch.Tensor,
        starts: torch.Tensor,
        rows: torch.Tensor,
        dflash_ring: DFlashRing,
    ) -> torch.Tensor:
        """Final hidden ``[bs*block, hidden]`` of the block ``[bonus, mask x (block-1)]`` at positions ``starts + j`` of ring rows ``rows``."""
        c = self.config
        bs, block = bonus.shape[0], dflash_ring.block
        x = self._mask_embedding.expand(bs, block, -1).clone()
        x[:, 0] = self._embed_tokens.forward(bonus)
        x = x.view(bs * block, -1)
        positions = (
            (starts.view(-1, 1) + torch.arange(block, device=bonus.device))
            .view(-1)
            .to(torch.int32)
        )
        token_rows = rows.repeat_interleave(block)
        scale = c.head_dim**-0.5
        max_pos = int(dflash_ring.cos_sin.shape[0])
        fused_conv_norm = dflash_fused_conv_norm_enabled()
        layers = self.layers.op_list
        num_layers = len(layers)
        residual = None
        h = None
        for i, layer in enumerate(layers):
            attn = layer.self_attn
            if h is None:
                h, residual = layer.input_layernorm.forward(x, residual)
            h, conv = layer.attention_conv.prepare(h, block)
            q = torch.empty(
                bs * block,
                self.num_local_heads * c.head_dim,
                dtype=h.dtype,
                device=h.device,
            )
            # the block's own K/V go into the ring, so the attention reads window and block alike
            norm_rope_store(
                attn.qkv_proj.forward(h),
                num_layers=1,
                num_q_heads=self.num_local_heads,
                q_out=q,
                q_norm=attn.q_norm.weight,
                k_norms=self._k_norms,
                cos_sin=dflash_ring.cos_sin,
                positions=positions,
                rows=token_rows,
                ring_k=dflash_ring.k,
                ring_v=dflash_ring.v,
                layer0=i,
                eps=c.rms_norm_eps,
                max_pos=max_pos,
            )
            if ring_attention is _DEFAULT_RING_ATTENTION:
                attn_out = ring_attention(
                    q,
                    dflash_ring.k,
                    dflash_ring.v,
                    i,
                    rows,
                    starts,
                    c.window,
                    scale,
                    dflash_ring.workspace,
                    c.causal,
                    max_pos=max_pos,
                )
            else:
                attn_out = ring_attention(
                    q,
                    dflash_ring.k,
                    dflash_ring.v,
                    i,
                    rows,
                    starts,
                    c.window,
                    scale,
                    dflash_ring.workspace,
                    c.causal,
                )
            o = attn.o_proj.forward(attn_out)
            if fused_conv_norm and residual is not None:
                h, residual = layer.attention_conv.finish_residual_norm(
                    o, conv, residual, layer.post_attention_layernorm, block
                )
            else:
                o = layer.attention_conv.finish(o, conv, block)
                h, residual = layer.post_attention_layernorm.forward(o, residual)
            h, conv = layer.mlp_conv.prepare(h, block)
            mlp_out = layer.mlp.forward(h)
            if fused_conv_norm and residual is not None:
                if i + 1 < num_layers:
                    h, residual = layer.mlp_conv.finish_residual_norm(
                        mlp_out, conv, residual, layers[i + 1].input_layernorm, block
                    )
                else:
                    h, _ = layer.mlp_conv.finish_residual_norm(
                        mlp_out,
                        conv,
                        residual,
                        self.norm,
                        block,
                        write_residual=False,
                    )
                    return h
            else:
                x = layer.mlp_conv.finish(mlp_out, conv, block)
                h = None
        return self.norm.forward(x, residual)[0]

    # ---------------------------------------------------------------- selector

    def note_context_tokens(self, token_ids) -> int:
        """Stage newly seen prompt/output tokens into the compressed draft head's dynamic context ring."""
        head = getattr(self, "_draft_head", None)
        if head is None:
            return 0
        return head.note_tokens(token_ids)

    def compute_candidates(
        self, hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The target head's top-K token ids and their fp32 logits over ``hidden [..., H]``, best first, so a tie in the walk takes the first."""
        x, k = hidden.reshape(-1, hidden.shape[-1]), self.config.selector_top_k
        draft_head = getattr(self, "_draft_head", None)
        if self._lm_head.tp_size == 1:
            if draft_head is not None:
                vals, ids = draft_head.local_top_k(x, k, self._top_k)
            else:
                vals, ids = self._top_k(self._lm_head.logits(x), k)
        else:
            vals, ids = self._gathered_top_k(x, k)
        shape = hidden.shape[:-1] + (-1,)
        return ids.long().view(shape), vals.float().view(shape)

    def _gathered_top_k(
        self, x: torch.Tensor, k: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The best ``k`` of every rank's vocab shard, gathered as (id, value) pairs instead of the logits; ties go to the lower id, so the order does not depend on the top-k kernel."""
        head = self._lm_head
        draft_head = getattr(self, "_draft_head", None)
        if draft_head is not None:
            vals, global_ids = draft_head.local_top_k(x, k, self._top_k)
        else:
            start, count = head.vocab_range
            # _local_logits is the head's shard GEMM, the seam a quantized head overrides; columns past count pad the last shard
            k_local = min(k, count)
            vals, ids = self._top_k(
                head._local_logits(x)[:, :count].contiguous(), k_local
            )
            if k_local < k:
                pad_n = k - k_local
                vals = torch.nn.functional.pad(vals, (0, pad_n), value=-float("inf"))
                ids = torch.nn.functional.pad(ids, (0, pad_n), value=0)
            global_ids = ids.long() + start
        pairs = torch.stack([global_ids.float(), vals.float()], dim=-1)
        # PyNCCL stacks the ranks on dim 0: [tp*n, k, 2] -> [n, tp*k, 2]
        pairs = (
            self._comm.all_gather(pairs)
            .view(head.tp_size, *pairs.shape)
            .transpose(0, 1)
            .reshape(x.shape[0], -1, 2)
        )
        ids, order = pairs[..., 0].long().sort(dim=-1)
        vals, order = (
            pairs[..., 1].gather(-1, order).sort(dim=-1, descending=True, stable=True)
        )
        return vals[:, :k].contiguous(), ids.gather(-1, order[:, :k])
