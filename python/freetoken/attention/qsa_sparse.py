"""Qwen3.8-Flash-Next QSA compressed-block sparse attention backend.

Serves ``AttnType.QSA`` over ``kvcache/qsa_pool.py``: paged GQA K/V for the 12 full-attention
layers, a compressed index-key slab holding one key per ``index_ratio`` tokens, and a
per-request pending ring for the group a forward leaves open. The 36 GDN layers never reach
this backend, and the model has no dense attention layer, so :meth:`forward` is not served --
``models/qwen4_exp/attention.py`` calls :meth:`qsa_plan` before its projections, then
:meth:`qsa_prepare` (steps 1-4, one kernel), :meth:`qsa_select` (5) and :meth:`qsa_attend` (6).

One QSA layer's forward, all ragged over ``[T, ...]`` metadata:

1. pool each row's closing group (members at positions >= ``cached_len`` come from this
   forward's raw index keys, the older ones from the pending ring), zero-centered rmsnorm it
   and rope it at the group's first position, then scatter it into the slab row
   ``out_loc // index_ratio`` (rows whose group does not close land on the request's scratch
   row and are never read);
2. store this forward's last ``ring_capacity`` raw index keys per request into the ring;
3. norm+rope the indexer queries at their own positions;
4. norm+rope the attention q/k and store K/V at ``batch.out_loc``;
5. score every COMPLETE visible block (``sum_h relu(<q_h, k_bar_b>) / sqrt(index_head_dim)``,
   clamped to ``kvlen // index_ratio`` -- slab rows are never cleared, so stale rows must stay
   unreachable), take the top ``index_budget // index_ratio`` blocks, expand them to token
   indices plus the causal tail of the open group;
6. attend to exactly those tokens.

Addressing: the engine pins ``page_size == 64`` (this backend's ``page_sizes``), so a group of
``index_ratio`` tokens never straddles a page and ``block_table[req, p] = page_table[req, p *
64] // 64`` names both the K/V page and, viewed as ``page_size // index_ratio`` compressed
rows, the block's slab page. Decode stages that table plus the live lengths and table_idx into
static buffers (``prepare_for_replay``) so the whole path is CUDA-graph capturable.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from freetoken.core import Batch, get_global_ctx
from freetoken.env import ENV
from freetoken.utils import init_logger

from .base import AttentionSpec, BaseAttnBackend, BaseAttnMetadata

logger = init_logger(__name__)

if TYPE_CHECKING:
    from freetoken.models import ModelConfig

_CPU_PINNED = {"device": "cpu", "dtype": torch.int32, "pin_memory": True}
# Block-score transient budget (vLLM's number): the fp32 [rows, n_blocks] logits tile is
# 256 KB per row at a 1M-token context, so a long prefill must be scored in row chunks.
_LOGITS_WORKSPACE_BYTES = 128 << 20
_SCORE_ROWS = 16  # prefill query rows per score program (qsa_mqa_paged_rows)


def _uniform_rows(seqlens_q: list[int]) -> int:
    """Rows per request when every request has the same small number (decode, spec verify), else 1."""
    from freetoken.kernel.triton.qsa.score import MAX_ROWS_PER_REQUEST

    rows = seqlens_q[0] if seqlens_q else 1
    return (
        rows
        if 1 <= rows <= MAX_ROWS_PER_REQUEST and all(n == rows for n in seqlens_q)
        else 1
    )


TORCH_TOPK_ENV = "FREETOKEN_QSA_TORCH_TOPK"
FI_ATTEND_ENV = "FREETOKEN_QSA_FI_ATTEND"
# KVSTATS selection statistics: a selected token more than this far behind its query row counts as old
QSA_SELECTION_AGES = (16384, 65536, 262144)


def _resolve_fi_qsa_attend(
    device: torch.device,
    dtype: torch.dtype,
    kv_format_name: str,
    head_dim: int,
    group_size: int,
) -> Callable | None:
    """FlashInfer native SM80-SM90 CUDA QSA sparse paged attention (nvfp4/bf16 + fused output_gate)."""
    if os.getenv(FI_ATTEND_ENV, "1").strip().lower() in ("0", "false", "no", "off"):
        logger.info(f"qsa_sparse attend: triton ({FI_ATTEND_ENV}=0)")
        return None
    if (
        device.type != "cuda"
        or torch.version.hip is not None
        or dtype != torch.bfloat16
        or kv_format_name not in ("nvfp4", "none")
        or head_dim != 256
        or not (1 <= group_size <= 16)
    ):
        return None
    try:
        cap = torch.cuda.get_device_capability(device)
    except (RuntimeError, AssertionError):
        return None
    if not ((8, 0) <= cap <= (9, 0)):
        return None
    try:
        from flashinfer.sparse import qsa_sparse_paged_attention as fi_qsa_attend
    except (ImportError, RuntimeError) as exc:
        logger.info(f"qsa_sparse attend: triton (flashinfer unavailable: {exc})")
        return None
    logger.info(
        f"qsa_sparse attend: flashinfer CUDA ({kv_format_name}, sm_{cap[0]}{cap[1]}, fused output_gate)"
    )
    return fi_qsa_attend


def _resolve_block_topk() -> Callable | None:
    """The in-repo Triton selection (top-k and expansion), or None to fall back on torch.topk."""
    if os.getenv(TORCH_TOPK_ENV, "0") == "1":
        logger.info(f"qsa_sparse block top-k: torch.topk ({TORCH_TOPK_ENV}=1)")
        return None
    try:
        from freetoken.kernel.triton.qsa import qsa_select
    except Exception as exc:
        logger.info(f"qsa_sparse block top-k: torch.topk (triton unavailable: {exc})")
        return None
    logger.info("qsa_sparse block top-k: triton qsa_select")
    return qsa_select


@dataclass
class QSASparseMetadata(BaseAttnMetadata):
    # fmt: off
    is_decode:        bool
    last_indices:     torch.Tensor  # gpu
    qo_indptr_cpu:    torch.Tensor  # cpu pinned int32 [bs+1]
    kv_len_cpu:       torch.Tensor  # cpu pinned int32 [bs]
    rows_per_req:     int = 1       # >1: every request has this many consecutive rows (spec verify), scored together
    max_extend_len:   int = 1       # most rows of one request in this forward
    # Ragged per-token / per-request addressing. Decode defers these to the static graph
    # buffers (prepare_for_replay) or to a lazy eager snapshot at the first QSA layer.
    token_to_req:     torch.Tensor | None = None  # [T] int32
    cu_seqlens:       torch.Tensor | None = None  # [bs+1] int32
    seq_lens:         torch.Tensor | None = None  # [bs] int32, device_len
    ring_slots:       torch.Tensor | None = None  # [bs] int32, Req.table_idx
    block_table:      torch.Tensor | None = None  # [bs, W//page_size] int32, physical page ids
    # Per-forward scatter plans, built once by the first QSA layer and reused by the rest.
    # positions is bound here (not in prepare_metadata) because a capture batch has none yet.
    cmp_rows:         torch.Tensor | None = None  # [T] int32, compressed slab destination
    ring_rows:        torch.Tensor | None = None  # [T] int32, flat ring row or -1
    positions:        torch.Tensor | None = None  # [T] int32, logical query positions
    # mrope only, built once per forward: row r of the caches is token r's [cos | sin] (queries) or its group start's (keys)
    q_rope_cache:     torch.Tensor | None = None  # [T, rotary_dim] float32
    k_rope_cache:     torch.Tensor | None = None  # [T, rotary_dim] float32
    # Prefill scoring: row-tile maps per (start, end) row chunk, built by the first QSA layer.
    score_tiles:      dict | None = None
    union_groups:     tuple | None = None
    shared_plan:      tuple | None = None
    is_prefill:       bool = False
    use_dense_bypass: bool = False
    q_index:          torch.Tensor | None = None  # [T, index_heads, index_head_dim], the current layer's normed+roped index queries
    # fmt: on

    def get_last_indices(self, bs: int) -> torch.Tensor:
        return self.last_indices[:bs]


class QSASparseAttnBackend(BaseAttnBackend):
    def __init__(self, config: ModelConfig) -> None:
        from freetoken.kvcache.qsa_pool import QSAKVCache

        args = config.qwen4_args
        assert args is not None, "qsa_sparse backend needs ModelConfig.qwen4_args"
        self.head_dim = config.head_dim
        self.index_heads = args.index_n_heads
        self.token_topk = args.index_budget
        self.kvcache = get_global_ctx().kv_cache
        assert isinstance(self.kvcache, QSAKVCache), (
            f"qsa_sparse backend needs a QSA pool, got {type(self.kvcache).__name__}"
        )
        self.device = self.kvcache.device
        self.dtype = self.kvcache.dtype
        self.index_dtype = torch.uint8 if self.kvcache.index_fp8 else self.dtype
        self.index_head_dim = self.kvcache.index_head_dim
        self.ratio = self.kvcache.index_ratio
        self.ring_capacity = self.kvcache.ring_capacity
        self.page_size = get_global_ctx().page_size
        assert self.page_size % self.ratio == 0, (
            f"QSA needs page_size ({self.page_size}) divisible by index_ratio ({self.ratio})"
        )
        self.cmp_page_size = self.page_size // self.ratio
        self.block_topk = self.token_topk // self.ratio
        self.select_width = self.token_topk + self.ratio - 1
        assert self.token_topk % self.ratio == 0, (
            "QSA budget must be a whole number of blocks"
        )
        # The sparse attend kernel bakes 1/sqrt(head_dim) into its exp2 scale.
        assert config.attn_sm_scale in (None, self.head_dim**-0.5), (
            "qsa_sparse serves the default 1/sqrt(head_dim) attention scale only"
        )
        # QSA layer -> index slab slot, in sparse-layer order (the pool's own convention).
        group = self._qsa_group(config)
        self._idx_slot = {lid: i for i, lid in enumerate(group.layer_ids)}
        self.rotary_config = group.rotary_config
        assert (group.rotary_config.scaling or {}).get("rope_type") != "proportional", (
            "qsa_prepare ropes the attention q/k with the indexer's rope table, which is not the attention's under proportional rope"
        )
        self._index_cos_sin: torch.Tensor | None = None
        self._section_table: torch.Tensor | None = None
        if group.rotary_config.mrope_section is not None:
            from freetoken.layers.rotary import build_section_table

            self._section_table = build_section_table(
                tuple(group.rotary_config.mrope_section),
                group.rotary_config.mrope_layout,
            ).to(self.device)

        from freetoken.kernel.triton.qsa import FUSED_KV_FORMATS

        self.kv_format = self.kvcache.kv_format.name
        assert self.kv_format in FUSED_KV_FORMATS, (
            f"qsa_prepare cannot store {self.kv_format} K/V"
        )
        self._block_topk_kernel = _resolve_block_topk()
        from freetoken.distributed import get_tp_info
        from freetoken.utils import div_even

        tp = get_tp_info()
        local_q = div_even(config.num_qo_heads, tp.size)
        local_kv = div_even(config.num_kv_heads, tp.size, allow_replicate=True)
        self._fi_attend = _resolve_fi_qsa_attend(
            self.device,
            self.dtype,
            self.kvcache.kv_format.name,
            self.head_dim,
            local_q // local_kv,
        )
        # Both FlashInfer CUDA and Triton qsa_sparse_paged_attention fuse output_gate.
        self.supports_fused_output_gate = True
        self._indices_width = (
            self.select_width + 1 if self._fi_attend is not None else self.select_width
        )
        # decode staging (static buffers under CUDA graphs; eager decode snapshots per step)
        self._graph: dict[str, torch.Tensor] = {}
        self.eager_select_scratch: torch.Tensor | None = None
        self.capture_bs: list[int] = []
        self._capture_rows_per_req = 1

    @staticmethod
    def _qsa_group(config: ModelConfig):
        from freetoken.models.config import FullAttentionGroupConfig

        groups = [
            g
            for g in config.attention_groups
            if isinstance(g, FullAttentionGroupConfig) and g.index_ratio > 1
        ]
        assert len(groups) == 1, f"expected one QSA attention group, got {len(groups)}"
        return groups[0]

    # ----- slab views ---------------------------------------------------------------------
    def _cmp_pages(self, slot: int) -> torch.Tensor:
        """The compressed slab as ``[pages, page_size // ratio, 1, dim]``, the score kernel's
        paged layout. The scratch rows past ``cmp_scratch_base`` stay out of the view."""
        rows = self.kvcache.cmp_k_cache(slot)[: self.kvcache.cmp_scratch_base]
        return rows.view(-1, self.cmp_page_size, 1, self.index_head_dim)

    def _index_rope_cache(self) -> torch.Tensor:
        """cos/sin table of the indexer rope: same rotary_dim and frequencies as the main
        attention with ``head_size`` 128 instead of 256, so the attention's own table.

        The table itself (not RotaryEmbedding.forward) because the indexer's norm+rope is one
        fused kernel and the compressed keys rope at their group's position, not the query's."""
        if self._index_cos_sin is None:
            from freetoken.layers.rotary import rope_cos_sin_table

            rotary = self.rotary_config
            with torch.device(self.device):
                self._index_cos_sin = rope_cos_sin_table(
                    self.index_head_dim,
                    rotary.rotary_dim,
                    rotary.max_position,
                    rotary.base,
                    tuple(rotary.scaling.items()) if rotary.scaling else None,
                )
        return self._index_cos_sin

    # ----- metadata -----------------------------------------------------------------------
    def prepare_metadata(self, batch: Batch) -> None:
        reqs = batch.padded_reqs if hasattr(batch, "padded_reqs") else batch.reqs
        seqlens_q = [r.extend_len for r in reqs]
        seqlens_k = [r.device_len for r in reqs]
        is_decode = getattr(batch, "phase", None) == "decode"
        qo_indptr = (
            torch.tensor([0] + seqlens_q, **_CPU_PINNED).cumsum_(0).to(torch.int32)
        )
        kv_len = torch.tensor(seqlens_k, **_CPU_PINNED)
        last = (qo_indptr[1:].to(torch.int32) - 1).to(self.device, non_blocking=True)
        md = QSASparseMetadata(
            is_decode=is_decode,
            last_indices=last,
            qo_indptr_cpu=qo_indptr,
            kv_len_cpu=kv_len,
            rows_per_req=_uniform_rows(seqlens_q),
            max_extend_len=max(seqlens_q, default=1),
        )
        md.is_prefill = getattr(batch, "phase", None) == "prefill"
        batch.attn_metadata = md
        if not is_decode:
            table_idx = torch.tensor([r.table_idx for r in reqs], **_CPU_PINNED)
            md.cu_seqlens = qo_indptr.to(self.device, non_blocking=True)
            # on device: a CPU repeat_interleave over 2+ requests starts the OpenMP pool on every verify step
            md.token_to_req = torch.repeat_interleave(
                torch.arange(len(reqs), dtype=torch.int32, device=self.device),
                md.cu_seqlens.diff(),
                output_size=sum(seqlens_q),
            )
            md.seq_lens = kv_len.to(self.device, non_blocking=True)
            md.ring_slots = table_idx.to(self.device, non_blocking=True)
            md.block_table = self._block_table(md.ring_slots.to(torch.int64))
        # Decode addressing is DEFERRED: a graph-bound step stages it into the static
        # buffers (prepare_for_replay), an eager step snapshots at the first QSA layer.

    def _block_base_view(self) -> torch.Tensor:
        """Every-``page_size``-th column of the page table: the per-page base slots. A strided
        VIEW, so gathering rows through it materializes only [bs, W/page_size]."""
        return get_global_ctx().page_table[:, :: self.page_size]

    def _scores_in_row_tiles(self, md: QSASparseMetadata) -> bool:
        """Score 16 prefill query rows of one request per program (verify/decode use grouped ``qsa_mqa_paged``)."""
        return self.index_heads == 4 and md.is_prefill

    def _block_table(self, table_idx: torch.Tensor) -> torch.Tensor:
        return (
            self._block_base_view().index_select(0, table_idx) // self.page_size
        ).to(torch.int32)

    def _stage_decode(
        self, md: QSASparseMetadata, bs: int, table_idx: torch.Tensor
    ) -> None:
        """Copy this step's addressing into the static graph buffers and point the metadata
        at them (restage-per-replay, m3/dsa precedent)."""
        self._graph["block_table"][:bs].copy_(
            self._block_base_view().index_select(0, table_idx) // self.page_size
        )
        self._graph["kvlen"][:bs].copy_(
            md.kv_len_cpu.to(self.device, non_blocking=True)
        )
        self._graph["table_idx"][:bs].copy_(table_idx)
        md.block_table = self._graph["block_table"][:bs]
        md.seq_lens = self._graph["kvlen"][:bs]
        md.ring_slots = self._graph["table_idx"][:bs]
        md.token_to_req = self._graph["token_to_req"][: bs * self._capture_rows_per_req]
        md.rows_per_req = _uniform_rows([self._capture_rows_per_req])
        md.cu_seqlens = self._graph["cu_seqlens"][: bs + 1]

    def _snapshot_decode(self, md: QSASparseMetadata, batch: Batch) -> None:
        """Eager decode (not graph-staged): this step's rows, once per forward. The live
        page-table row may mutate for the next batch while this one runs, so gather now."""
        reqs = batch.padded_reqs if hasattr(batch, "padded_reqs") else batch.reqs
        bs = len(reqs)
        table_idx = torch.tensor([r.table_idx for r in reqs], **_CPU_PINNED)
        md.ring_slots = table_idx.to(self.device, non_blocking=True)
        md.block_table = self._block_table(md.ring_slots.to(torch.int64))
        md.seq_lens = md.kv_len_cpu.to(self.device, non_blocking=True)
        md.token_to_req = torch.arange(bs, dtype=torch.int32, device=self.device)
        md.cu_seqlens = torch.arange(bs + 1, dtype=torch.int32, device=self.device)
        md.rows_per_req = 1

    # ----- dense layers -------------------------------------------------------------------
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer_id: int,
        batch: Batch,
        attn_spec: AttentionSpec | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError(
            "qsa_sparse serves QSA layers only (Qwen3.8-Flash-Next has no dense attention "
            "layer); the QSA layer calls qsa_plan, qsa_prepare, qsa_select and qsa_attend"
        )

    # ----- QSA layers ---------------------------------------------------------------------
    def qsa_plan(self, layer_id: int, batch: Batch) -> None:
        """Build this forward's index-write plan at the first QSA layer, before the projections."""
        md = batch.attn_metadata
        assert isinstance(md, QSASparseMetadata)
        if md.block_table is None:
            self._snapshot_decode(md, batch)
        if self._idx_slot[layer_id] == 0 or md.cmp_rows is None:
            # Rebuilt at the first QSA layer of every forward, not cached on the metadata: a
            # capture batch runs its warmup and its capture through ONE metadata object, and a
            # cached plan would bake the warmup's addresses into the graph.
            self._plan_index_writes(md, batch)

    def qsa_prepare(
        self, attn, index, layer_id: int, batch: Batch
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Norm+rope q/k and the index rows, store K/V, refresh the index cache; return q ``[T, num_q, head_dim]`` and the raw gate ``[T, num_q * head_dim]``."""
        from freetoken.kernel.triton.qsa import qsa_prepare, qsa_store_rows

        md = batch.attn_metadata
        assert isinstance(md, QSASparseMetadata)
        slot = self._idx_slot[layer_id]
        rows = attn.qkv.shape[0]
        md.q_index = self._scratch(
            "q_index",
            rows,
            self.index_heads,
            self.index_head_dim,
            dtype=self.index_dtype,
        )
        # NOTE: in one kernel a ring write can hit a row a straddling group still has to read once a request has more rows than this
        store_ring = md.max_extend_len <= self.ring_capacity - self.ratio + 1
        ring = self.kvcache.pending_ring(slot)
        q, gate = qsa_prepare(
            attn.qkv,
            attn.num_q_heads,
            attn.num_kv_heads,
            attn.q_norm_weight,
            attn.k_norm_weight,
            attn.eps,
            index.q,
            index.k,
            index.q_norm_weight,
            index.k_norm_weight,
            index.eps,
            md.positions,
            self._index_rope_cache(),
            md.q_rope_cache,
            md.k_rope_cache,
            batch.out_loc,
            md.token_to_req,
            md.cu_seqlens,
            md.ring_slots,
            md.cmp_rows,
            md.ring_rows,
            ring,
            self.kvcache.cmp_k_cache(slot),
            md.q_index,
            self.ratio,
            store_ring,
            self.kv_format,
            *self.fused_kv_caches(layer_id),
        )
        if not store_ring:
            qsa_store_rows(ring, md.ring_rows, index.k)
        return q, gate

    def fused_kv_caches(self, layer_id: int) -> tuple[torch.Tensor | None, ...]:
        """Slot-flat K/V caches and their scales (None without scales) for the prepare kernel."""
        k_cache, v_cache = (
            self.kvcache.k_cache(layer_id),
            self.kvcache.v_cache(layer_id),
        )
        flat = (-1, *k_cache.shape[2:])
        return (
            k_cache.view(flat),
            v_cache.view(flat),
            self.kvcache.k_scale(layer_id),
            self.kvcache.v_scale(layer_id),
        )

    def _should_dense_bypass(self, md: QSASparseMetadata) -> bool:
        """True when a prefill batch fits inside both FREETOKEN_QSA_DENSE_BYPASS and the exact QSA budget."""
        threshold = int(ENV.QSA_DENSE_BYPASS.value or 0)
        if threshold <= 0 or not md.is_prefill or md.kv_len_cpu.numel() == 0:
            return False
        cap = min(threshold, self.token_topk + self.ratio - 1)
        max_seq_len = int(md.kv_len_cpu.max().item())
        if max_seq_len <= 0 or max_seq_len > cap:
            return False
        if (
            getattr(type(self)._select, "__qualname__", "")
            == "selection_spy.<locals>.spy"
        ):
            return False
        return True

    def qsa_select(self, layer_id: int, batch: Batch) -> torch.Tensor | None:
        """Return each row's selected token indices from the index cache ``qsa_prepare`` just refreshed."""
        md = batch.attn_metadata
        assert isinstance(md, QSASparseMetadata) and md.q_index is not None
        if self._should_dense_bypass(md):
            md.use_dense_bypass = True
            return None
        md.use_dense_bypass = False
        return self._select(md.q_index, md, self._idx_slot[layer_id])

    def qsa_attend(
        self,
        q: torch.Tensor,
        indices: torch.Tensor | None,
        layer_id: int,
        batch: Batch,
        *,
        output_gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Attend each row over its selected tokens; ``qsa_prepare`` stored this forward's K/V."""
        from freetoken.kernel.triton.qsa import (
            qsa_dense_paged_attention,
            qsa_sparse_paged_attention,
            qsa_union_eligible,
            qsa_union_group_map,
            qsa_union_paged_attention,
            union_group_shape,
        )

        md = batch.attn_metadata
        assert isinstance(md, QSASparseMetadata)
        k_cache = self.kvcache.k_cache(layer_id)
        v_cache = self.kvcache.v_cache(layer_id)
        if indices is None or md.use_dense_bypass:
            return qsa_dense_paged_attention(
                q,
                k_cache,
                v_cache,
                md.block_table,
                md.cu_seqlens,
                md.seq_lens,
                md.positions,
                md.max_extend_len,
                out=torch.empty_like(q),
                kv_format=self.kvcache.kv_format,
                k_scale=self.kvcache.k_scale(layer_id),
                v_scale=self.kvcache.v_scale(layer_id),
                output_gate=output_gate,
            )
        if md.is_prefill and qsa_union_eligible(
            q.shape[0],
            q.shape[1],
            k_cache.shape[2],
            self.head_dim,
            self.ratio,
            self.page_size,
        ):
            if md.union_groups is None:
                g_rows, _, _, _ = union_group_shape(q.shape[1] // k_cache.shape[2])
                md.union_groups = qsa_union_group_map(
                    md.qo_indptr_cpu,
                    md.kv_len_cpu,
                    g_rows,
                    self.ratio,
                    self.device,
                )
            triton_indices = (
                indices[:, : self.select_width]
                if indices.shape[1] != self.select_width
                else indices
            )
            return qsa_union_paged_attention(
                q,
                k_cache,
                v_cache,
                triton_indices,
                md.block_table,
                md.seq_lens,
                md.positions,
                md.union_groups,
                self.ratio,
                self.block_topk,
                out=torch.empty_like(q),
                kv_format=self.kvcache.kv_format,
                k_scale=self.kvcache.k_scale(layer_id),
                v_scale=self.kvcache.v_scale(layer_id),
                output_gate=output_gate,
            )
        if self._fi_attend is not None and output_gate is not None:
            out = torch.empty_like(q)
            if self.kvcache.kv_format.name == "nvfp4":
                pages, page_size, kv_heads, _ = k_cache.shape
                sf_shape = (pages, page_size, kv_heads, self.head_dim // 16)
                k_sf = (
                    self.kvcache.k_scale(layer_id)
                    .view(sf_shape)
                    .view(torch.float8_e4m3fn)
                )
                v_sf = (
                    self.kvcache.v_scale(layer_id)
                    .view(sf_shape)
                    .view(torch.float8_e4m3fn)
                )
                return self._fi_attend(
                    q,
                    k_cache,
                    v_cache,
                    indices,
                    md.block_table,
                    md.token_to_req,
                    md.is_prefill,
                    out=out,
                    k_scale=1.0,
                    v_scale=1.0,
                    output_gate=output_gate,
                    k_sf=k_sf,
                    v_sf=v_sf,
                    backend="default",
                )
            return self._fi_attend(
                q,
                k_cache,
                v_cache,
                indices,
                md.block_table,
                md.token_to_req,
                md.is_prefill,
                out=out,
                output_gate=output_gate,
                backend="default",
            )
        triton_indices = (
            indices[:, : self.select_width]
            if indices.shape[1] != self.select_width
            else indices
        )
        return qsa_sparse_paged_attention(
            q,
            k_cache,
            v_cache,
            triton_indices,
            md.block_table,
            md.token_to_req,
            torch.empty_like(q),
            kv_format=self.kvcache.kv_format,
            k_scale=self.kvcache.k_scale(layer_id),
            v_scale=self.kvcache.v_scale(layer_id),
            is_prefill=md.is_prefill,
            output_gate=output_gate,
            positions=batch.positions if batch.positions is not None else None,
        )

    def qsa_store_kv_only(
        self,
        attn,  # models.qwen4_exp.attention.QSAAttentionInputs
        index,  # models.qwen4_exp.attention.QSAIndexerInputs
        layer_id: int,
        batch: Batch,
    ) -> None:
        """Update paged K/V, compressed index slab, and pending ring without scoring or attending.

        Used by the final QSA layer on intermediate chunks of a multi-chunk prefill whose
        output residuals are never consumed (bit-exact with full QSA forward on all caches).
        """
        self.qsa_plan(layer_id, batch)
        self.qsa_prepare(attn, index, layer_id, batch)

    def _plan_index_writes(self, md: QSASparseMetadata, batch: Batch) -> None:
        """Per-token slab row and ring row for this forward; the other QSA layers reuse it
        (it is layer-invariant). Pure device arithmetic: no host sync, graph-capturable."""
        from freetoken.kernel.triton.qsa import qsa_plan_index_writes

        md.positions = batch.positions
        mrope = self._section_table is not None
        md.cmp_rows, md.ring_rows, q_rope, k_rope = qsa_plan_index_writes(
            batch.out_loc,
            batch.positions,
            md.token_to_req,
            md.ring_slots,
            md.cu_seqlens,
            self.ratio,
            self.ring_capacity,
            self.kvcache.cmp_scratch_base,
            rope_positions=batch.get_attn_positions() if mrope else None,
            slot_positions=self.kvcache.rope_positions if mrope else None,
            cos_sin=self._index_rope_cache() if mrope else None,
            section_table=self._section_table,
        )
        if mrope:
            md.q_rope_cache, md.k_rope_cache = q_rope, k_rope

    def _select(
        self, q_index: torch.Tensor, md: QSASparseMetadata, slot: int
    ) -> torch.Tensor:
        """Score complete visible blocks, take the top-k, expand them to token indices."""
        from freetoken.kernel.triton.qsa import (
            SHARED_PREFIX_GROUP_ROWS,
            SHARED_PREFIX_MIN_PAGES,
            expand_qsa_block_indices,
            qsa_mqa_paged,
            qsa_mqa_paged_rows,
            qsa_mqa_shared_prefix,
            qsa_plan_shared_prefix,
            qsa_score_tile_map,
        )

        rows = q_index.shape[0]
        positions = md.positions
        cmp_pages = self._cmp_pages(slot)
        columns = md.block_table.shape[1] * self.cmp_page_size
        indices = self._scratch("indices", rows, self._indices_width, dtype=torch.int32)
        row_tiles = self._scores_in_row_tiles(md)
        group = 1 if row_tiles else md.rows_per_req
        select = self._block_topk_kernel
        min_scored = self.block_topk if select is not None else 0
        rows_per_chunk = max(
            group, _LOGITS_WORKSPACE_BYTES // max(columns * 4, 1) // group * group
        )
        bs = md.block_table.shape[0]
        use_shared_prefix = (
            bool(ENV.QSA_SHARED_PREFIX_INDEX.value)
            and not md.is_prefill
            and not row_tiles
            and self.index_heads == 4
            and bs >= 2
            and 1 <= group <= SHARED_PREFIX_GROUP_ROWS // 2
            and rows == bs * group
            and rows_per_chunk >= rows
            and md.block_table.shape[1] >= SHARED_PREFIX_MIN_PAGES
        )
        shared_plan: tuple[torch.Tensor, ...] | None = None
        if use_shared_prefix:
            if slot == 0 or md.shared_plan is None:
                md.shared_plan = qsa_plan_shared_prefix(
                    md.block_table,
                    md.seq_lens,
                    positions,
                    self.cmp_page_size,
                    self.ratio,
                    rows_per_request=group,
                    min_shared_pages=SHARED_PREFIX_MIN_PAGES,
                    min_scored=min_scored,
                    buffers=self._shared_plan_buffers(bs),
                )
            shared_plan = md.shared_plan
        for start in range(0, rows, rows_per_chunk):
            end = min(start + rows_per_chunk, rows)
            chunk = slice(start, end)
            logits = self._scratch("logits", end - start, columns, dtype=torch.float32)
            visible = self._scratch("visible", end - start, dtype=torch.int32)
            tile_map: torch.Tensor | None = None
            if row_tiles:
                if md.score_tiles is None:
                    md.score_tiles = {}
                tile_map = md.score_tiles.get((start, end))
                if tile_map is None:
                    tile_map = qsa_score_tile_map(
                        md.qo_indptr_cpu, start, end, _SCORE_ROWS, self.device
                    )
                    md.score_tiles[(start, end)] = tile_map
            if tile_map is not None:
                qsa_mqa_paged_rows(
                    q_index[chunk],
                    cmp_pages,
                    md.block_table,
                    tile_map,
                    md.token_to_req[chunk],
                    positions[chunk],
                    md.seq_lens,
                    self.ratio,
                    logits,
                    visible,
                    rows_per_tile=_SCORE_ROWS,
                    min_scored=min_scored,
                )
            else:
                req_start_col: torch.Tensor | None = None
                if shared_plan is not None:
                    (
                        req_start_col,
                        group_leader,
                        group_cols,
                        group_rows_t,
                        group_nrows,
                    ) = shared_plan
                    qsa_mqa_shared_prefix(
                        q_index[chunk],
                        cmp_pages,
                        md.block_table,
                        group_leader,
                        group_cols,
                        group_rows_t,
                        group_nrows,
                        logits,
                    )
                qsa_mqa_paged(
                    q_index[chunk],
                    cmp_pages,
                    md.block_table,
                    md.token_to_req[chunk],
                    positions[chunk],
                    md.seq_lens,
                    self.ratio,
                    logits,
                    visible,
                    rows_per_request=group,
                    min_scored=min_scored,
                    start_col=req_start_col,
                )
            if select is not None:
                select(
                    logits,
                    md.block_table,
                    md.token_to_req[chunk],
                    positions[chunk],
                    md.seq_lens,
                    cmp_pages.shape[0],
                    self.cmp_page_size,
                    self.ratio,
                    self.token_topk,
                    indices[chunk],
                    self.select_scratch_rows(end - start, columns, rows_per_chunk),
                )
            else:
                blocks = self._scratch(
                    "blocks", end - start, self.block_topk, dtype=torch.int32
                )
                self._top_blocks(logits, visible, blocks)
                expand_qsa_block_indices(
                    blocks,
                    positions[chunk],
                    md.seq_lens,
                    md.token_to_req[chunk],
                    self.ratio,
                    self.token_topk,
                    indices[chunk],
                )
        return indices

    def _top_blocks(
        self,
        logits: torch.Tensor,
        visible: torch.Tensor,
        blocks: torch.Tensor,
    ) -> None:
        """Top ``block_topk`` complete blocks per row with torch.topk, row-relative, -1 padded."""
        assert blocks.shape == (logits.shape[0], self.block_topk), (
            f"qsa block top-k output must be [rows, {self.block_topk}], got {tuple(blocks.shape)}"
        )
        # The score kernel only writes columns below visible_blocks; mask the rest so a
        # stale row cannot win a slot. Real block scores are relu sums, never -inf.
        columns = logits.shape[1]
        column = torch.arange(columns, dtype=torch.int32, device=logits.device)
        logits.masked_fill_(column.unsqueeze(0) >= visible.unsqueeze(1), -float("inf"))
        width = min(self.block_topk, columns)
        values, chosen = torch.topk(logits, width, dim=-1)
        blocks[:, :width] = torch.where(
            values > -float("inf"), chosen.to(torch.int32), -1
        )
        if width < self.block_topk:
            blocks[:, width:] = -1

    def select_scratch_width(self, columns: int) -> int:
        """int32 columns per row the Triton selection wants as scratch, 0 when it wants none."""
        if self._block_topk_kernel is None:
            return 0
        from freetoken.kernel.triton.qsa import qsa_select_scratch_width

        return qsa_select_scratch_width(columns, self.block_topk)

    def select_scratch_rows(
        self, rows: int, columns: int, max_rows: int | None = None
    ) -> torch.Tensor | None:
        """The selection's split scratch: the static decode buffer when it fits, else a kept buffer of ``max_rows`` rows.

        Both are zeroed once; the kernel leaves its counters at zero after every launch.
        """
        width = self.select_scratch_width(columns)
        if not width:
            return None
        for buffer in (self._graph.get("select_scratch"), self.eager_select_scratch):
            if (
                buffer is not None
                and rows <= buffer.shape[0]
                and buffer.shape[1] == width
            ):
                return buffer[:rows]
        self.eager_select_scratch = torch.zeros(
            (max(rows, max_rows or 0), width), dtype=torch.int32, device=self.device
        )
        return self.eager_select_scratch[:rows]

    def _shared_plan_buffers(self, bs: int) -> tuple[torch.Tensor, ...] | None:
        """Static graph buffers for the shared-prefix planner when captured, else None."""
        max_groups = max(1, bs // 2)
        req_start = self._graph.get("shared_req_start_col")
        if (
            req_start is None
            or bs > req_start.shape[0]
            or max_groups > self._graph["shared_group_leader"].shape[0]
        ):
            return None
        return (
            req_start[:bs],
            self._graph["shared_req_assigned"][:bs],
            self._graph["shared_group_leader"][:max_groups],
            self._graph["shared_group_cols"][:max_groups],
            self._graph["shared_group_rows"][:max_groups],
            self._graph["shared_group_nrows"][:max_groups],
        )

    # ----- scratch ------------------------------------------------------------------------
    def _scratch(
        self, name: str, rows: int, *shape: int, dtype: torch.dtype
    ) -> torch.Tensor:
        """A per-forward transient: the static decode buffer when it is wide enough (so a
        captured graph keeps one address), otherwise a fresh allocation."""
        buffer = self._graph.get(name)
        if buffer is not None and rows <= buffer.shape[0] and buffer.shape[1:] == shape:
            return buffer[:rows]
        return torch.empty((rows, *shape), dtype=dtype, device=self.device)

    # ----- CUDA graph (decode) --------------------------------------------------------------
    def init_capture_graph(
        self, max_seq_len: int, bs_list: list[int], rows_per_req: int = 1
    ) -> None:
        self.capture_bs = sorted(bs_list)
        self._capture_rows_per_req = rows_per_req
        max_bs = max(bs_list)
        rows = max_bs * rows_per_req
        width = get_global_ctx().page_table.shape[1]
        pages = -(-width // self.page_size)
        columns = pages * self.cmp_page_size
        group = _uniform_rows([rows_per_req])
        chunk = max(
            group,
            min(rows, _LOGITS_WORKSPACE_BYTES // max(columns * 4, 1) // group * group),
        )
        select_scratch = self.select_scratch_width(columns)

        def empty(*shape: int, dtype: torch.dtype) -> torch.Tensor:
            return torch.empty(shape, dtype=dtype, device=self.device)

        self._graph = {
            "block_table": torch.zeros(
                (max_bs, pages), dtype=torch.int32, device=self.device
            ),
            "kvlen": torch.zeros(max_bs, dtype=torch.int32, device=self.device),
            "table_idx": torch.zeros(max_bs, dtype=torch.int32, device=self.device),
            "token_to_req": torch.arange(
                max_bs, dtype=torch.int32, device=self.device
            ).repeat_interleave(rows_per_req),
            "cu_seqlens": torch.arange(
                max_bs + 1, dtype=torch.int32, device=self.device
            )
            * rows_per_req,
            "logits": empty(chunk, columns, dtype=torch.float32),
            "visible": empty(rows, dtype=torch.int32),
            "blocks": empty(rows, self.block_topk, dtype=torch.int32),
            "indices": empty(rows, self._indices_width, dtype=torch.int32),
            "q_index": empty(
                rows, self.index_heads, self.index_head_dim, dtype=self.index_dtype
            ),
        }
        if select_scratch:
            # zero once: the selection leaves its split counters at zero after every launch
            self._graph["select_scratch"] = torch.zeros(
                (chunk, select_scratch), dtype=torch.int32, device=self.device
            )
        if max_bs >= 2 and self.index_heads == 4:
            from freetoken.kernel.triton.qsa import SHARED_PREFIX_GROUP_ROWS

            max_groups = max(1, max_bs // 2)
            self._graph["shared_req_start_col"] = torch.zeros(
                max_bs, dtype=torch.int32, device=self.device
            )
            self._graph["shared_req_assigned"] = torch.zeros(
                max_bs, dtype=torch.int32, device=self.device
            )
            self._graph["shared_group_leader"] = torch.full(
                (max_groups,), -1, dtype=torch.int32, device=self.device
            )
            self._graph["shared_group_cols"] = torch.zeros(
                max_groups, dtype=torch.int32, device=self.device
            )
            self._graph["shared_group_rows"] = torch.full(
                (max_groups, SHARED_PREFIX_GROUP_ROWS),
                -1,
                dtype=torch.int32,
                device=self.device,
            )
            self._graph["shared_group_nrows"] = torch.zeros(
                max_groups, dtype=torch.int32, device=self.device
            )

    def prepare_for_capture(self, batch: Batch) -> None:
        self.prepare_metadata(batch)
        md = batch.attn_metadata
        assert isinstance(md, QSASparseMetadata)
        bs = batch.size
        dummy = torch.full(
            (bs,), batch.padded_reqs[0].table_idx, dtype=torch.int64, device=self.device
        )
        self._stage_decode(md, bs, dummy)

    def prepare_for_replay(self, batch: Batch) -> None:
        md = batch.attn_metadata
        assert isinstance(md, QSASparseMetadata)
        assert batch.active_table_idx is not None, (
            "graph batch is missing its page-table rows"
        )
        self._stage_decode(
            md, batch.padded_size, batch.active_table_idx.to(torch.int64)
        )

    def reset_capture(self) -> None:
        super().reset_capture()
        self._graph = {}

    def selection_view(self, rows: int) -> torch.Tensor | None:
        """The last QSA layer's selected token indices of a decode or verify step, rows ``[0, rows)``; None
        without the static decode buffers (graphs off), where each step's selection is a transient."""
        buffer = self._graph.get("indices")
        return (
            buffer[:rows, : self.select_width]
            if buffer is not None and rows <= buffer.shape[0]
            else None
        )


def qsa_selection_stats(
    indices: torch.Tensor,
    positions: torch.Tensor,
    row_uids: list[int],
    previous: dict,
    ages: tuple = QSA_SELECTION_AGES,
) -> tuple[dict, dict]:
    """Statistics of one sampled step's selection (host tensors).

    ``indices [rows, w]``: selected token positions, -1 padded; ``positions [rows]``: each row's query position;
    ``row_uids``: each row's request. Counts the selected tokens more than ``a`` positions behind their row for each
    age ``a``, and for each request seen in ``previous`` (uid -> its last selection) how many tokens of its current
    selection (the union over its rows) the previous one held. Returns (counts, uid -> current selection).
    """
    valid = indices >= 0
    behind = positions.to(torch.int64).unsqueeze(1) - indices.to(torch.int64)
    counts = {
        "rows": indices.shape[0],
        "tokens": int(valid.sum()),
        "overlap_hits": 0,
        "overlap_tokens": 0,
        "overlap_reqs": 0,
    }
    for a in ages:
        counts[f"old{a}"] = int((valid & (behind > a)).sum())
    uids = torch.tensor(row_uids)
    current = {}
    for uid in dict.fromkeys(row_uids):
        rows = indices[uids == uid]
        selection = torch.unique(rows[rows >= 0])
        current[uid] = selection
        if uid in previous:
            counts["overlap_hits"] += int(torch.isin(selection, previous[uid]).sum())
            counts["overlap_tokens"] += selection.numel()
            counts["overlap_reqs"] += 1
    return counts, current


class QSASelectionSampler:
    """``FREETOKEN_QSA_SELECTION_STATS=N``: every N decode or verify steps, copy the last QSA layer's selection of
    the step to the host on the engine stream after the step (outside the graph, no change to its numerics) and
    aggregate :func:`qsa_selection_stats` for the KVSTATS line. The overlap compares samples N steps apart."""

    def __init__(self, every: int) -> None:
        self.every = every
        self.steps = 0
        self.pending = None
        self.previous: dict = {}
        self.window: dict = {}
        self.samples = self.skipped = 0

    def after_forward(self, batch: Batch, backend) -> None:
        self._take_ready()
        self.steps += 1
        if self.steps % self.every:
            return
        rows_per_req = batch.rows_per_req or 1
        rows = len(batch.reqs) * rows_per_req
        select = getattr(
            backend, "selection_view", None
        )  # only the QSA backend has one
        view = select(rows) if select is not None else None
        if view is None or self.pending is not None:
            self.skipped += 1
            return
        pin = view.is_cuda
        indices = torch.empty(view.shape, dtype=view.dtype, pin_memory=pin).copy_(
            view, non_blocking=pin
        )
        positions = torch.empty(
            rows, dtype=batch.positions.dtype, pin_memory=pin
        ).copy_(batch.positions[:rows], non_blocking=pin)
        event = None
        if pin:
            event = torch.cuda.Event()
            event.record()
        uids = [r.uid for r in batch.reqs for _ in range(rows_per_req)]
        self.pending = (indices, positions, uids, event)

    def _take_ready(self) -> None:
        if self.pending is None or (
            self.pending[3] is not None and not self.pending[3].query()
        ):
            return
        indices, positions, uids, _ = self.pending
        self.pending = None
        counts, current = qsa_selection_stats(indices, positions, uids, self.previous)
        # requests missing from this sample have finished or left the batch
        self.previous = current
        self.samples += 1
        for key, value in counts.items():
            self.window[key] = self.window.get(key, 0) + value

    def line(self) -> str | None:
        """The window's ``qsa ...`` part of the KVSTATS line, or None without samples; starts a new window."""
        self._take_ready()
        if not self.samples and not self.skipped:
            return None
        w, tokens = self.window, self.window.get("tokens", 0)
        old = " ".join(
            f"old{a // 1024}k={w.get(f'old{a}', 0) / tokens if tokens else 0:.3f}"
            for a in QSA_SELECTION_AGES
        )
        hits, base = w.get("overlap_hits", 0), w.get("overlap_tokens", 0)
        text = (
            f"qsa samples={self.samples} skipped={self.skipped} rows={w.get('rows', 0)} tokens={tokens} {old} "
            f"overlap={hits / base if base else 0:.3f}/{w.get('overlap_reqs', 0)}"
        )
        self.window, self.samples, self.skipped = {}, 0, 0
        return text


__all__ = [
    "QSASelectionSampler",
    "QSASparseAttnBackend",
    "QSASparseMetadata",
    "qsa_selection_stats",
]
