# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
# Adapted from SGLang (kernels/ops/elementwise.py, ``_fused_gate_sigmoid_mul_add``)
"""Gated shared-expert epilogue: the gate reduction and the sigmoid-mul-add.

The routed experts may write into ``hidden_states`` in place, so the gate reduction runs
before them and the mul-add after.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl
from freetoken.env import env_bool
from freetoken.utils.arch import is_sm90_supported


def _sm89_wave_tune() -> bool:
    return env_bool("FREETOKEN_SM89_WAVE_TUNE", True)


def fused_router_enabled() -> bool:
    """Whether fused router + top-k + EP-remap + shared-gate sigmoid is enabled (FREETOKEN_FUSED_ROUTER, default 1)."""
    return env_bool("FREETOKEN_FUSED_ROUTER", True)


@functools.cache
def _pdl_supported() -> bool:
    return is_sm90_supported()


def _reduction_warps(hidden_dim: int, num_tokens: int) -> int:
    warps = max(min(triton.next_power_of_2(triton.cdiv(hidden_dim, 256)), 32), 4)
    return min(warps, 8) if num_tokens >= 1024 else warps


@triton.jit
def _gate_sigmoid_kernel(
    hidden_ptr,
    weight_ptr,
    gate_ptr,
    stride_h,
    HIDDEN: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
    STREAM_IN: tl.constexpr = False,
) -> None:
    IN_EVICT: tl.constexpr = "evict_first" if STREAM_IN else ""
    # row * stride can overflow int32 for large token counts.
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < HIDDEN

    w = tl.load(weight_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    h = tl.load(
        hidden_ptr + row * stride_h + offs,
        mask=mask,
        other=0.0,
        eviction_policy=IN_EVICT,
    ).to(tl.float32)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()

    tl.store(gate_ptr + row, tl.sigmoid(tl.sum(h * w, axis=0)))


def shared_gate_sigmoid(
    hidden_states: torch.Tensor, gate_weight: torch.Tensor
) -> torch.Tensor:
    """Per-token ``sigmoid(hidden_states @ gate_weight)`` as fp32 [num_tokens]."""
    num_tokens, hidden_dim = hidden_states.shape
    assert hidden_states.stride(1) == 1, "shared gate requires unit inner stride"
    assert gate_weight.shape == (hidden_dim,) and gate_weight.is_contiguous()

    gate = torch.empty(num_tokens, dtype=torch.float32, device=hidden_states.device)
    _gate_sigmoid_kernel[(num_tokens,)](
        hidden_states,
        gate_weight,
        gate,
        hidden_states.stride(0),
        HIDDEN=hidden_dim,
        BLOCK_SIZE=triton.next_power_of_2(hidden_dim),
        launch_pdl=_pdl_supported(),
        STREAM_IN=_sm89_wave_tune(),
        num_warps=_reduction_warps(hidden_dim, num_tokens),
    )
    return gate


@triton.jit
def _gate_mul_add_kernel(
    routed_ptr,
    shared_ptr,
    gate_ptr,
    out_ptr,
    stride_r,
    stride_s,
    stride_o,
    HIDDEN: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
    STREAM_IN: tl.constexpr = False,
) -> None:
    IN_EVICT: tl.constexpr = "evict_first" if STREAM_IN else ""
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    offs = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < HIDDEN

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    gate = tl.load(gate_ptr + row)
    routed = tl.load(
        routed_ptr + row * stride_r + offs,
        mask=mask,
        other=0.0,
        eviction_policy=IN_EVICT,
    ).to(tl.float32)
    shared = tl.load(
        shared_ptr + row * stride_s + offs,
        mask=mask,
        other=0.0,
        eviction_policy=IN_EVICT,
    ).to(tl.float32)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()

    tl.store(out_ptr + row * stride_o + offs, routed + gate * shared, mask=mask)


def shared_gate_mul_add(
    routed: torch.Tensor, shared: torch.Tensor, gate: torch.Tensor
) -> torch.Tensor:
    """``routed + gate[:, None] * shared`` into a fresh tensor."""
    num_tokens, hidden_dim = routed.shape
    assert shared.shape == routed.shape
    assert routed.stride(1) == 1 and shared.stride(1) == 1
    assert gate.shape == (num_tokens,)

    out = torch.empty_like(routed)
    block_size = min(triton.next_power_of_2(hidden_dim), 2048)
    _gate_mul_add_kernel[(num_tokens, triton.cdiv(hidden_dim, block_size))](
        routed,
        shared,
        gate,
        out,
        routed.stride(0),
        shared.stride(0),
        out.stride(0),
        HIDDEN=hidden_dim,
        BLOCK_SIZE=block_size,
        launch_pdl=_pdl_supported(),
        STREAM_IN=_sm89_wave_tune(),
        num_warps=4,
    )
    return out


@triton.jit
def _fused_topk_ep_shared_gate_kernel(
    hidden_ptr,
    gate_w_ptr,
    logits_ptr,
    out_weights_ptr,
    out_indices_ptr,
    out_gate_ptr,
    stride_h,
    stride_lm,
    stride_ln,
    stride_wm,
    stride_wk,
    stride_im,
    stride_ik,
    ep_offset,
    ep_local,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
    N_EXPERTS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    RENORMALIZE: tl.constexpr,
    EP_REMAP: tl.constexpr,
    STREAM_IN: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    """Fused per-token shared-gate sigmoid + softmax top-k routing + EP remap in one launch.

    Stage 1 (shared gate) finishes and stores ``out_gate_ptr[row]`` before Stage 2 loads
    ``logits_ptr``, keeping their vector register live ranges disjoint. Ties in top-k pick the
    lowest expert ID (matching ``moe_router._router_triton_kernel``). EP remap happens AFTER
    renormalization so local partial sums across EP ranks sum to 1.0 after all-reduce.
    """
    IN_EVICT: tl.constexpr = "evict_first" if STREAM_IN else ""
    row = tl.program_id(0).to(tl.int64)

    # Stage 1: shared_gate_sigmoid(hidden_states[row], gate_weight)
    offs_h = tl.arange(0, BLOCK_H)
    mask_h = offs_h < HIDDEN
    w = tl.load(gate_w_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    h = tl.load(
        hidden_ptr + row * stride_h + offs_h,
        mask=mask_h,
        other=0.0,
        eviction_policy=IN_EVICT,
    ).to(tl.float32)
    gate_val = tl.sigmoid(tl.sum(h * w, axis=0))
    tl.store(out_gate_ptr + row, gate_val)

    # Stage 2: softmax + top-k + optional renormalize + optional EP remap
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N_EXPERTS
    logits = tl.load(
        logits_ptr + row * stride_lm + offs_n * stride_ln,
        mask=mask_n,
        other=0.0,
        eviction_policy=IN_EVICT,
    ).to(tl.float32)

    ranked = tl.where(mask_n, logits, -float("inf"))
    row_max = tl.max(ranked, axis=0)
    exp_row = tl.where(mask_n, tl.exp(ranked - row_max), 0.0)
    activated = exp_row / tl.sum(exp_row, axis=0)

    # Map NaN logits to a finite floor (matches _router_triton_kernel).
    cur = tl.where(ranked == ranked, ranked, -1e30)
    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < TOP_K
    selected_vals = tl.zeros((BLOCK_K,), dtype=tl.float32)
    selected_idx = tl.zeros((BLOCK_K,), dtype=tl.int32)

    for k in tl.static_range(TOP_K):
        max_val = tl.max(cur, axis=0)
        lane_id = tl.where(cur == max_val, offs_n, N_EXPERTS + 1)
        win_lane = tl.min(lane_id, axis=0).to(tl.int32)
        win_activated = tl.sum(tl.where(offs_n == win_lane, activated, 0.0), axis=0)
        slot = offs_k == k
        selected_vals = tl.where(slot, win_activated, selected_vals)
        selected_idx = tl.where(slot, win_lane, selected_idx)
        cur = tl.where(offs_n == win_lane, -float("inf"), cur)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()

    if RENORMALIZE:
        routed_sum = tl.sum(tl.where(mask_k, selected_vals, 0.0), axis=0)
        selected_vals = selected_vals / tl.where(routed_sum > 0.0, routed_sum, 1.0)

    if EP_REMAP:
        local_idx = selected_idx - ep_offset
        valid_ep = (local_idx >= 0) & (local_idx < ep_local)
        selected_idx = tl.where(valid_ep, local_idx, -1)
        selected_vals = tl.where(valid_ep, selected_vals, 0.0)

    tl.store(
        out_weights_ptr + row * stride_wm + offs_k * stride_wk,
        selected_vals,
        mask=mask_k,
    )
    tl.store(
        out_indices_ptr + row * stride_im + offs_k * stride_ik,
        selected_idx,
        mask=mask_k,
    )


def fused_topk_ep_shared_gate(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    router_logits: torch.Tensor,
    *,
    topk: int,
    renormalize: bool = True,
    ep_size: int = 1,
    ep_offset: int = 0,
    ep_local: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(topk_weights, topk_ids, shared_gate)`` in one fused kernel launch.

    When ``ep_size > 1``, ``topk_ids`` are remapped onto ``[0, ep_local)`` with remote
    expert routes set to ``id = -1, weight = 0.0`` AFTER global renormalization.
    Supports CPU fallback for unit testing.
    """
    num_tokens, hidden_dim = hidden_states.shape
    num_experts = router_logits.shape[1]
    assert router_logits.ndim == 2 and router_logits.shape[0] == num_tokens
    assert hidden_states.stride(1) == 1, (
        "fused router requires unit inner stride on hidden_states"
    )
    assert gate_weight.shape == (hidden_dim,) and gate_weight.is_contiguous()
    local_e = num_experts if ep_local is None else int(ep_local)

    if not hidden_states.is_cuda:
        gate = torch.sigmoid(
            (hidden_states.float() * gate_weight.float().unsqueeze(0)).sum(dim=-1)
        )
        logits_f = router_logits.float()
        probs = torch.softmax(logits_f, dim=-1)
        # Match Triton's lowest-expert-id tie breaking on logits.
        ranked = torch.where(
            torch.isnan(logits_f), torch.full_like(logits_f, -1e30), logits_f
        )
        topk_ids_list = []
        topk_vals_list = []
        cur = ranked.clone()
        for _ in range(topk):
            idx = torch.argmax(cur, dim=-1)
            val = probs.gather(1, idx.unsqueeze(1)).squeeze(1)
            topk_ids_list.append(idx.to(torch.int32))
            topk_vals_list.append(val)
            cur.scatter_(1, idx.unsqueeze(1), float("-inf"))
        topk_ids = torch.stack(topk_ids_list, dim=-1).contiguous()
        topk_weights = torch.stack(topk_vals_list, dim=-1).contiguous()
        if renormalize:
            denom = topk_weights.sum(dim=-1, keepdim=True)
            topk_weights = topk_weights / torch.where(
                denom > 0.0, denom, torch.ones_like(denom)
            )
        if ep_size > 1:
            local_ids = topk_ids - ep_offset
            valid = (local_ids >= 0) & (local_ids < local_e)
            topk_ids = torch.where(valid, local_ids, -1).to(torch.int32).contiguous()
            topk_weights = torch.where(valid, topk_weights, 0.0).contiguous()
        return topk_weights, topk_ids, gate

    weights = torch.empty(
        (num_tokens, topk), dtype=torch.float32, device=hidden_states.device
    )
    indices = torch.empty(
        (num_tokens, topk), dtype=torch.int32, device=hidden_states.device
    )
    gate = torch.empty((num_tokens,), dtype=torch.float32, device=hidden_states.device)
    block_h = triton.next_power_of_2(hidden_dim)
    block_n = triton.next_power_of_2(num_experts)
    block_k = triton.next_power_of_2(topk)
    _fused_topk_ep_shared_gate_kernel[(num_tokens,)](
        hidden_states,
        gate_weight,
        router_logits,
        weights,
        indices,
        gate,
        hidden_states.stride(0),
        router_logits.stride(0),
        router_logits.stride(1),
        weights.stride(0),
        weights.stride(1),
        indices.stride(0),
        indices.stride(1),
        ep_offset,
        local_e,
        HIDDEN=hidden_dim,
        BLOCK_H=block_h,
        N_EXPERTS=num_experts,
        BLOCK_N=block_n,
        TOP_K=topk,
        BLOCK_K=block_k,
        RENORMALIZE=renormalize,
        EP_REMAP=ep_size > 1,
        STREAM_IN=_sm89_wave_tune(),
        launch_pdl=_pdl_supported(),
        num_warps=4,
    )
    return weights, indices, gate


__all__ = [
    "fused_router_enabled",
    "fused_topk_ep_shared_gate",
    "shared_gate_mul_add",
    "shared_gate_sigmoid",
]
