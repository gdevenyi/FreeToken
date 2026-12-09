"""Triton kernels for Qwen3.8-Flash-Next QSA sparse attention."""

from .attend import qsa_dense_paged_attention, qsa_sparse_paged_attention
from .compress import qsa_store_rows
from .expand import expand_qsa_block_indices
from .plan import qsa_plan_index_writes
from .prepare import FUSED_KV_FORMATS, qsa_prepare
from .score import (
    MAX_ROWS_PER_REQUEST,
    SHARED_PREFIX_GROUP_ROWS,
    SHARED_PREFIX_MIN_PAGES,
    qsa_mqa_paged,
    qsa_mqa_paged_rows,
    qsa_mqa_shared_prefix,
    qsa_plan_shared_prefix,
    qsa_plan_shared_prefix_cpu,
    qsa_score_tile_map,
)
from .topk import qsa_select, qsa_select_scratch_width
from .union_attend import (
    QSA_UNION_MIN_ROWS,
    qsa_union_eligible,
    qsa_union_group_map,
    qsa_union_paged_attention,
    union_group_shape,
)

__all__ = [
    "FUSED_KV_FORMATS",
    "MAX_ROWS_PER_REQUEST",
    "QSA_UNION_MIN_ROWS",
    "SHARED_PREFIX_GROUP_ROWS",
    "SHARED_PREFIX_MIN_PAGES",
    "expand_qsa_block_indices",
    "qsa_dense_paged_attention",
    "qsa_mqa_paged",
    "qsa_mqa_paged_rows",
    "qsa_mqa_shared_prefix",
    "qsa_plan_index_writes",
    "qsa_plan_shared_prefix",
    "qsa_plan_shared_prefix_cpu",
    "qsa_prepare",
    "qsa_score_tile_map",
    "qsa_select",
    "qsa_select_scratch_width",
    "qsa_sparse_paged_attention",
    "qsa_store_rows",
    "qsa_union_eligible",
    "qsa_union_group_map",
    "qsa_union_paged_attention",
    "union_group_shape",
]
