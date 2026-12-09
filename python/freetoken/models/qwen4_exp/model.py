"""Qwen3.8-Flash-Next decoder stack (text-only).

The residual state is ``R [T, hc_count*hidden]`` end to end: the embedding is repeated over the
``hc_count`` streams, every layer mixes them down to one ``[T, hidden]`` block input and injects
its output back, and the top-level mixer collapses them once before ``lm_head``. There is no
input/post layernorm and no final ``model.norm`` -- the hyper-connection norms are the only ones.

Layer contract: ``forward(R [T, hc*hidden], batch, pending) -> (R, (y, s))``. Each combine is
left to the next mix, which applies it with its own norm (``layer.combine`` applies the last one)::

    R  = R + ple(R, batch)                 # zero-based layer 1 only, after the pending combine
    R, x, s = attn_hc.mix(R, pending);  y = (GDN | QSA)(x)
    R, x, s = mlp_hc.mix(R, (y, s));    y = MoE(x)
    return R, (y, s)
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

from freetoken.core import get_global_ctx
from freetoken.layers import BaseOP, OPList, ParallelLMHead, VocabParallelEmbedding
from freetoken.layers.fp8_dynamic import Fp8ParallelLMHead
from freetoken.models.blocks import BaseLLMModel, embed_input_ids
from freetoken.models.config import fp8_dense_scale, fp8_lmhead_scale
from freetoken.models.qwen3_vl.vision import Qwen3VLVisionModel, QwenVLVisionMixin
from freetoken.utils import maybe_run_parallel, nvtx_annotate

from .attention import QSAAttentionInputs, Qwen4ExpAttention
from .config import PLE_NGRAM_STATE, use_fp8_dense, use_fp8_lmhead, use_int8_dense
from .hc import GatedResidual
from .moe import Qwen4ExpMoE
from .ple import PLELayer, advise_ple_hugepages, ple_thp_enabled


def last_chunk_crop_enabled() -> bool:
    """Enable last-chunk prefill crop before final-layer o_proj/MoE (FREETOKEN_LAST_CHUNK_CROP, default 1)."""
    raw = os.getenv("FREETOKEN_LAST_CHUNK_CROP")
    if raw is not None:
        return raw.strip().lower() in ("1", "true", "yes", "on")
    from freetoken.env import ENV

    return bool(ENV.LAST_CHUNK_CROP)


if TYPE_CHECKING:
    from freetoken.core import Batch
    from freetoken.models.blocks import FeatureSink
    from freetoken.models.config import ModelConfig


def build_linear_mixer(config: ModelConfig, layer_id: int, prefix: str) -> BaseOP:
    """GDN mixer of a linear_attention layer (Qwen3.5's GDN with a configurable output gate)."""
    from freetoken.layers.linear_attn import GatedDeltaNet

    g = config.linear_attention_group()
    dynamic_fp8 = use_fp8_dense(config, f"{prefix}.in_proj_qkvz")
    int8_dense = use_int8_dense(config, f"{prefix}.in_proj_qkvz")
    return GatedDeltaNet(
        hidden_size=config.hidden_size,
        num_k_heads=g.num_key_heads,
        num_v_heads=g.num_value_heads,
        head_k_dim=g.key_head_dim,
        head_v_dim=g.value_head_dim,
        conv_kernel_size=g.conv_kernel_dim,
        rms_norm_eps=config.rms_norm_eps,
        layer_id=layer_id,
        output_gate=g.output_gate,
        quant_config=config.quant,
        prefix=prefix,
        out_heads_tiled=config.qwen4_args.gdn_out_heads_tiled,
        dynamic_fp8=dynamic_fp8,
        fp8_channel=dynamic_fp8 and fp8_dense_scale() == "channel",
        int8_dense=int8_dense,
    )


class Qwen4ExpDecoderLayer(BaseOP):
    """One decoder layer over the hyper-connection streams (see the module docstring for the flow)."""

    def __init__(self, config: ModelConfig, layer_id: int, *, prefix: str = "") -> None:
        self._layer_id = layer_id
        self._is_linear = config.is_linear_layer(layer_id)
        if self._is_linear:
            self.linear_attn = build_linear_mixer(
                config, layer_id, f"{prefix}.linear_attn"
            )
        else:
            self.self_attn = Qwen4ExpAttention(
                config, layer_id, prefix=f"{prefix}.self_attn"
            )
        self.mlp = Qwen4ExpMoE(config, layer_id, prefix=f"{prefix}.mlp")
        self.attn_hyper_connection = GatedResidual(
            config, prefix=f"{prefix}.attn_hyper_connection"
        )
        self.mlp_hyper_connection = GatedResidual(
            config, prefix=f"{prefix}.mlp_hyper_connection"
        )
        self.ple = (
            PLELayer(config, layer_id, prefix=f"{prefix}.ple")
            if layer_id in config.qwen4_args.ple_layer_ids
            else None
        )

    @nvtx_annotate("Layer_{}_KV_ONLY", layer_id_field="_layer_id")
    def forward_kv_only(
        self,
        hidden: torch.Tensor,
        batch: Batch,
        pending: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        """Final-layer intermediate-chunk K/V-only update (bit-exact; skips QSA attend and MoE)."""
        if self.ple is not None:
            if pending is not None:
                hidden = self.attn_hyper_connection.combine(hidden, *pending)
                pending = None
            hidden = hidden + self.ple.forward(hidden, batch)
        _hidden, block_input, _inject = self.attn_hyper_connection.mix(hidden, pending)
        self.self_attn.forward_kv_only(block_input, batch)

    @nvtx_annotate("Layer_{}_CROPPED", layer_id_field="_layer_id")
    def forward_cropped(
        self,
        hidden: torch.Tensor,
        batch: Batch,
        pending: tuple[torch.Tensor, torch.Tensor] | None,
        crop_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Final-layer last-chunk prefill crop (llama.cpp 4c0ad42e6): updates KV/index state for all
        tokens, then crops to ``crop_indices`` BEFORE ``o_proj`` and ``MoE`` so only last-token
        rows pay final-layer output projection, MoE, and TP AllReduce."""
        if self.ple is not None:
            if pending is not None:
                hidden = self.attn_hyper_connection.combine(hidden, *pending)
                pending = None
            hidden = hidden + self.ple.forward(hidden, batch)
        hidden, block_input, inject = self.attn_hyper_connection.mix(hidden, pending)
        attn_op = self.self_attn
        backend = get_global_ctx().attn_backend
        fused_gate = getattr(backend, "supports_fused_output_gate", False)
        backend.qsa_plan(attn_op.layer_id, batch)
        stream, events = attn_op._side_stream_and_events(block_input.device)
        index, qkv = maybe_run_parallel(
            lambda: attn_op.indexer.forward(block_input),
            lambda: attn_op.qkv_proj.forward(block_input),
            *events,
            stream,
        )
        attn = QSAAttentionInputs(
            qkv,
            attn_op._local_num_q,
            attn_op._local_num_kv,
            attn_op.q_norm.weight,
            attn_op.k_norm.weight,
            attn_op.q_norm.eps,
        )
        q, gate = backend.qsa_prepare(attn, index, attn_op.layer_id, batch)
        indices = backend.qsa_select(attn_op.layer_id, batch)
        if fused_gate:
            gated = backend.qsa_attend(
                q,
                indices,
                attn_op.layer_id,
                batch,
                output_gate=gate.view(-1, attn_op._local_num_q, attn_op.head_dim),
            ).reshape(-1, attn_op._local_qo_dim)
        else:
            o = backend.qsa_attend(q, indices, attn_op.layer_id, batch)
            gated = o.reshape(-1, attn_op._local_qo_dim) * torch.sigmoid(gate)

        # Crop to final-token rows before o_proj, mlp_hyper_connection, and MoE.
        gated_c = gated.index_select(0, crop_indices)
        hidden_c = hidden.index_select(0, crop_indices)
        inject_c = inject.index_select(0, crop_indices)
        block_output_c = attn_op.o_proj.forward(gated_c)
        hidden_c, block_input_c, inject_c = self.mlp_hyper_connection.mix(
            hidden_c, (block_output_c, inject_c)
        )
        return hidden_c, (self.mlp.forward_parts(block_input_c), inject_c)

    @nvtx_annotate("Layer_{}", layer_id_field="_layer_id")
    def forward(
        self,
        hidden: torch.Tensor,
        batch: Batch,
        features: FeatureSink | None = None,
        pending: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Return the residual and this layer's MoE ``(y, s)`` combine, which the next mix applies; ``pending`` is the one of the layer before.

        ``features`` takes this layer's attention mix as the tap of the layer before.
        """
        if self.ple is not None:
            if pending is not None:
                hidden = self.attn_hyper_connection.combine(hidden, *pending)
                pending = None
            hidden = hidden + self.ple.forward(hidden, batch)
        hidden, block_input, inject = self.attn_hyper_connection.mix(hidden, pending)
        if features is not None:
            features.layer_output(self._layer_id - 1, block_input)
        if self._is_linear:
            block_output = self.linear_attn.forward(block_input)
        else:
            block_output = self.self_attn.forward(block_input, batch)
        hidden, block_input, inject = self.mlp_hyper_connection.mix(
            hidden, (block_output, inject)
        )
        return hidden, (self.mlp.forward_parts(block_input), inject)

    def combine(
        self, hidden: torch.Tensor, pending: tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        """Apply the MoE combine that ``forward`` returns."""
        return self.mlp_hyper_connection.combine(hidden, *pending)


class Qwen4ExpModel(BaseOP):
    def __init__(self, config: ModelConfig, *, prefix: str = "model") -> None:
        self.hc_count = config.qwen4_args.hc_count
        self.tap_via_attn_mix = config.qwen4_args.dflash_tap_via_attn_mix
        self.embed_tokens = VocabParallelEmbedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
            quant_config=config.quant,
            prefix=f"{prefix}.embed_tokens",
        )
        self.layers = OPList(
            [
                Qwen4ExpDecoderLayer(
                    config, layer_id, prefix=f"{prefix}.layers.{layer_id}"
                )
                for layer_id in range(config.num_layers)
            ]
        )
        self.hyper_connection_mixer = GatedResidual(
            config, use_combine=False, prefix=f"{prefix}.hyper_connection_mixer"
        )
        # plain tuple (not an OP child), so it never shows up in the state dict
        self._ple = tuple(
            layer.ple for layer in self.layers.op_list if layer.ple is not None
        )

    @property
    def ple_layers(self) -> list[PLELayer]:
        """The PLE layers in decoder order -- the seam the loader attaches table backends to."""
        return list(self._ple)

    def forward(self, input_ids: torch.Tensor, batch: Batch) -> torch.Tensor:
        hidden = embed_input_ids(self.embed_tokens, input_ids, batch)
        # torch.cat is ~2x faster than .repeat on small decode/verify rows on SM89; repeat wins on wide prefills.
        hidden = (
            torch.cat((hidden,) * self.hc_count, dim=-1)
            if hidden.shape[0] <= 256
            else hidden.repeat(1, self.hc_count)
        )
        orig_t = hidden.shape[0]
        meta = None
        features = batch.features
        wanted = features.wanted_layers if features is not None else ()
        layers = self.layers.op_list
        last_idx = len(layers) - 1
        ctx = get_global_ctx()
        attn_backend = getattr(ctx, "attn_backend", None)
        kv_only_last = (
            batch.is_prefill
            and getattr(batch, "kld", None) is None
            and bool(batch.reqs)
            and all(type(r).__name__ == "ChunkedReq" for r in batch.reqs)
            and last_idx not in wanted
            and not (self.tap_via_attn_mix and (last_idx - 1) in wanted)
            and (features is None or not getattr(features, "needs_final_hidden", True))
            and not layers[last_idx]._is_linear
            and layers[last_idx].ple is None
            and hasattr(attn_backend, "qsa_store_kv_only")
        )
        crop_indices: torch.Tensor | None = None
        if (
            last_chunk_crop_enabled()
            and batch.is_prefill
            and not kv_only_last
            and getattr(batch, "kld", None) is None
            and features is None
            and not layers[last_idx]._is_linear
            and layers[last_idx].ple is None
            and attn_backend is not None
            and hasattr(layers[last_idx].self_attn, "o_proj")
            and hasattr(layers[last_idx].self_attn, "qkv_proj")
            and hasattr(layers[last_idx].self_attn, "indexer")
            and getattr(batch, "attn_metadata", None) is not None
            and hasattr(batch.attn_metadata, "get_last_indices")
            and batch.size > 0
        ):
            cand = batch.attn_metadata.get_last_indices(batch.size)
            if 0 < cand.numel() < orig_t:
                crop_indices = cand.to(device=hidden.device, dtype=torch.long)
        if self.tap_via_attn_mix:
            assert last_idx not in wanted, "the last layer has no next layer to tap"
        pending = None
        try:
            if self._ple:
                from .ple import build_ple_metadata, commit_ngram_context

                meta = build_ple_metadata(batch, self._ple[0].args, input_ids.device)
                for ple in (
                    self._ple
                ):  # gather the pinned-host PLE rows while the early layers run
                    ple.start_prefetch(batch, meta)
            for i, layer in enumerate(layers):
                if i == last_idx and kv_only_last:
                    layer.forward_kv_only(hidden, batch, pending)
                    break
                if i == last_idx and crop_indices is not None:
                    hidden, pending = layer.forward_cropped(
                        hidden, batch, pending, crop_indices
                    )
                    break
                if self.tap_via_attn_mix:
                    hidden, pending = layer.forward(
                        hidden, batch, features if i - 1 in wanted else None, pending
                    )
                    continue
                hidden, pending = layer.forward(hidden, batch, None, pending)
                if i in wanted:
                    hidden, pending = layer.combine(hidden, pending), None
                    features.layer_output(i, hidden, num_streams=self.hc_count)
        finally:
            if self._ple:
                for ple in self._ple:
                    ple.drop_prefetch()
        if meta is not None and meta.is_verify:
            # the commit rolls the context by the accepted rows only
            ctx.linear_state_pool.verify_handler(PLE_NGRAM_STATE).stash(meta)
        elif meta is not None:
            # single writer: the layers only read the context, so a second PLE layer's
            # prefetch sees the un-rolled window
            commit_ngram_context(meta, getattr(batch, "fla_metadata", None))
        if kv_only_last:
            return torch.zeros(
                (orig_t, self.embed_tokens.embedding_dim),
                dtype=hidden.dtype,
                device=hidden.device,
            )
        if crop_indices is not None:
            cropped = self.hyper_connection_mixer.mix(hidden, pending)[1]
            out = cropped.new_zeros((orig_t, self.embed_tokens.embedding_dim))
            out.index_copy_(0, crop_indices, cropped)
            return out
        if features is not None:
            if pending is not None:
                hidden, pending = layers[-1].combine(hidden, pending), None
            # a draft reads the residual streams before the final mix
            features.final_hidden(hidden)
        return self.hyper_connection_mixer.mix(hidden, pending)[1]


def _check_ple_override(path: str, layer) -> None:
    """A --ple-table must have this model's row width and cover every row its n-gram hash can address."""
    from .gguf import check_ple_table
    from .weight import check_ple_table_lut4, is_lut4_ple_path

    emb = layer.ple_embedding
    need = int(emb.ngram_heads_offsets[-1]) + int(emb.ngram_heads_vocab_sizes[-1])
    if is_lut4_ple_path(path):
        check_ple_table_lut4(path, head_dim=layer.args.ngram_head_dim, rows_needed=need)
        return
    check_ple_table(path, head_dim=layer.args.ngram_head_dim, rows_needed=need)


class Qwen4ExpForCausalLM(BaseLLMModel):
    def __init__(self, config: ModelConfig) -> None:
        self._config = config
        self.model = Qwen4ExpModel(config)
        if use_fp8_lmhead(config):
            self.lm_head = Fp8ParallelLMHead(
                num_embeddings=config.vocab_size,
                embedding_dim=config.hidden_size,
                channel=fp8_lmhead_scale() == "channel",
            )
        else:
            self.lm_head = ParallelLMHead(
                num_embeddings=config.vocab_size,
                embedding_dim=config.hidden_size,
                tie_word_embeddings=config.tie_word_embeddings,
                tied_embedding=self.model.embed_tokens
                if config.tie_word_embeddings
                else None,
                quant_config=config.quant,
                prefix="lm_head",
            )
        super().__init__()

    def load_host_tables(self, engine_config) -> int:
        """Attach the PLE n-gram table (pinned checkpoint bank, or zeros for dummy weights); returns the pinned host bytes the engine reserves from its pin budget."""
        ple_layers = self.model.ple_layers
        if not ple_layers:
            return 0
        from .ple import PinnedUVATable, ZeroTable, derive_ngram_hash_constants

        if getattr(engine_config, "use_dummy_weight", False):
            # Dummy fill leaves the int64 hash buffers garbage (a zero vocab size divides by
            # zero in the hash), so re-derive the real constants and read a zero table.
            for ple in ple_layers:
                args = ple.args
                mult, sizes, offsets = derive_ngram_hash_constants(
                    vocab_size=self._config.vocab_size,
                    ngram_size=args.ngram_size,
                    num_ngram_heads=args.num_ngram_heads,
                    ngram_vocab_size_base=args.ngram_vocab_size_base,
                    ple_layer_index=ple.ple_index,
                )
                emb = ple.ple_embedding
                emb.layer_multipliers.copy_(torch.tensor(mult, dtype=torch.int64))
                emb.ngram_heads_vocab_sizes.copy_(
                    torch.tensor(sizes, dtype=torch.int64)
                )
                emb.ngram_heads_offsets.copy_(torch.tensor(offsets, dtype=torch.int64))
                emb.attach_table(
                    ZeroTable(offsets[-1] + sizes[-1], args.ngram_head_dim)
                )
            return 0

        from freetoken.models.gguf.reader import is_gguf_path

        from .weight import (
            is_lut4_ple_path,
            load_ple_table,
            load_ple_table_gguf,
            load_ple_table_lut4,
        )

        override = getattr(engine_config, "ple_table", None)
        if override:
            _check_ple_override(override, ple_layers[0])
        if engine_config.ple_backend == "disk":
            if is_lut4_ple_path(override or engine_config.model_path):
                raise ValueError("lut4-gptq PLE tables require --ple-backend pinned")
            from .ple_disk import DiskRowTable, resolve_row_source, source_from_gguf

            # one WAIT node per captured graph: the flag protocol supports a single consume
            assert len(ple_layers) == 1, (
                "disk PLE backend expects exactly one PLE layer"
            )
            emb, args = ple_layers[0].ple_embedding, ple_layers[0].args
            # hash with the state-dict-loaded constants, the same source the pinned path reads
            constants = {
                "num_ngram_heads": args.num_ngram_heads,
                "layer_multipliers": emb.layer_multipliers.tolist(),
                "per_head_vocab_sizes": emb.ngram_heads_vocab_sizes.tolist(),
                "per_head_offsets": emb.ngram_heads_offsets.tolist(),
                "eos_token_id": args.ngram_boundary_token_id,
                "image_token_id": args.image_token_id,
            }
            rows = engine_config.decode_rows_per_req
            disk_table = DiskRowTable(
                source_from_gguf(override)
                if override
                else resolve_row_source(engine_config.model_path),
                constants,
                # verify graphs stop at max_running_req requests, decode graphs at cuda_graph_max_bs
                max_graph_rows=engine_config.max_running_req * rows
                if rows > 1
                else max(256, engine_config.cuda_graph_max_bs or 0),
                # an eager decode or verify step stages max_running_req * rows tokens, which can exceed a prefill forward
                max_eager_tokens=max(
                    engine_config.max_forward_len,
                    engine_config.max_running_req * rows,
                ),
            )
            self._ple_table = disk_table
            for ple in ple_layers:
                ple.ple_embedding.attach_table(disk_table)
            # engine enters this around every dispatch; the graph itself never waits on the disk
            self.forward_host_ctx = disk_table.forward_host_ctx
            return 0

        from freetoken.distributed import try_get_tp_cpu_group

        ple_device = ple_layers[0].ple_embedding.layer_multipliers.device
        ple_kwargs = {
            "pin": False,
            "device": ple_device if ple_device.type == "cuda" else None,
            "tp_cpu_group": getattr(engine_config, "tp_cpu_group", None)
            or try_get_tp_cpu_group(),
        }
        if override:
            if is_lut4_ple_path(override):
                table = load_ple_table_lut4(
                    override, self._config.qwen4_args, **ple_kwargs
                )
            else:
                table = load_ple_table_gguf(
                    override, self._config.qwen4_args, **ple_kwargs
                )
        elif is_lut4_ple_path(engine_config.model_path):
            table = load_ple_table_lut4(
                engine_config.model_path, self._config.qwen4_args, **ple_kwargs
            )
        elif is_gguf_path(engine_config.model_path):
            table = load_ple_table_gguf(
                engine_config.model_path, self._config.qwen4_args, **ple_kwargs
            )
        else:
            table = load_ple_table(
                engine_config.model_path, self._config.qwen4_args, **ple_kwargs
            )
        # Advise MADV_HUGEPAGE before cudaHostRegister locks PFNs into GPU page tables.
        if ple_thp_enabled():
            tp_grp = ple_kwargs["tp_cpu_group"]
            is_shmem = bool(
                tp_grp is not None
                and torch.distributed.is_initialized()
                and torch.distributed.get_world_size(tp_grp) > 1
            )
            advise_ple_hugepages(table.bank.tensor, is_shmem=is_shmem)
        if torch.cuda.is_available():
            table.bank.pin()
        self._ple_table = table  # owns the pinned HostBank; keep it alive
        for ple in ple_layers:
            ple.ple_embedding.attach_table(
                PinnedUVATable(
                    table.bank.tensor,
                    float(table.weight_scale),
                    device=ple_device,
                    weight_lut=table.weight_lut,
                    group_size=table.group_size,
                    head_dim=table.head_dim,
                )
            )
        return table.bank.nbytes

    def clear_graph_staging(self) -> None:
        for layer in self.model.layers.op_list:
            ple = getattr(layer, "ple", None)
            table = getattr(getattr(ple, "ple_embedding", None), "_table", None)
            if table is not None and hasattr(table, "clear_graph_staging"):
                table.clear_graph_staging()

    def forward(self) -> torch.Tensor:
        batch = get_global_ctx().batch
        # the model hands its pre-mix streams to batch.features itself
        return self.lm_head.forward(
            self.model.forward(batch.input_ids, batch), export_hidden=False
        )


class Qwen4ExpForConditionalGeneration(QwenVLVisionMixin, Qwen4ExpForCausalLM):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        if config.is_multimodal:
            assert not config.vision_config.deepstack_visual_indexes, (
                "Qwen3.8 consumes no DeepStack features"
            )
            self.visual = Qwen3VLVisionModel(
                config.vision_config, quant_config=config.quant, prefix="visual"
            )


__all__ = [
    "Qwen4ExpDecoderLayer",
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4ExpModel",
    "build_linear_mixer",
    "last_chunk_crop_enabled",
]
