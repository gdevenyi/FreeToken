"""Inline-dequant per-channel / per-tensor FP8 (W8A16) grouped-MoE Triton kernels.

Serves checkpoints such as ``primitive-ai/Qwen4-35B-A3B-mixed-NVFP4-FP8`` whose routed
experts store FP8-E4M3 weights with one FP32 scale per output row (per-tensor scales are
broadcast to per-row at pack time).

Both decode and prefill keep activations in BF16/FP16 (W8A16) and accumulate in FP32 on
standard BF16/FP16 tensor cores, avoiding sm_89 Ada's 14-bit FP8 MMA accumulator
truncation while halving expert HBM traffic vs BF16.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from freetoken.kernel.triton.e4m3_compat import (
    e4m3_kernel_view,
    e4m3_u8_to_f32,
)

_TL = {
    torch.bfloat16: tl.bfloat16,
    torch.float16: tl.float16,
    torch.float32: tl.float32,
}


@triton.jit
def _decode_fp8_tensor_moe_kernel(
    a_ptr,  # [M, K] activation (bf16/fp16)
    w_ptr,  # [E, N, K] float8_e4m3fn
    s_ptr,  # [E, N] float32 per-row scale
    c_ptr,  # [M, TOP_K, N] output
    topk_weights_ptr,
    topk_ids_ptr,
    total_routes,
    N,
    K,
    stride_am,
    stride_ak,
    stride_we,
    stride_wn,
    stride_wk,
    stride_se,
    stride_sn,
    stride_cm,
    stride_ck,
    stride_cn,
    stride_twm,
    stride_twk,
    stride_tidm,
    stride_tidk,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    TOP_K: tl.constexpr,
    A_ROW_IS_ROUTE: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    compute_type: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    route_id = tl.program_id(0)
    n_block = tl.program_id(1)
    token_id = route_id // TOP_K
    route_k = route_id - token_id * TOP_K
    offs_n = n_block * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N

    slot = tl.load(topk_ids_ptr + token_id * stride_tidm + route_k * stride_tidk).to(
        tl.int64
    )
    c_ptrs = c_ptr + token_id * stride_cm + route_k * stride_ck + offs_n * stride_cn
    if slot < 0:
        tl.store(c_ptrs, 0, mask=(route_id < total_routes) & n_mask)
        return

    a_row = route_id if A_ROW_IS_ROUTE else token_id
    a_base = a_ptr + a_row * stride_am
    w_slot = w_ptr + slot * stride_we
    s_slot = s_ptr + slot * stride_se

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for kb in range(tl.cdiv(K, BLOCK_K)):
        offs_k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
        if EVEN_K:
            k_mask = tl.full((BLOCK_K,), True, tl.int1)
        else:
            k_mask = offs_k < K
        w_ptrs = w_slot + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk
        w_mask = n_mask[:, None] & k_mask[None, :]
        if w_ptr.dtype.element_ty == tl.uint8:
            w = e4m3_u8_to_f32(
                tl.load(w_ptrs, mask=w_mask, other=0, eviction_policy="evict_first")
            )
        else:
            w = tl.load(
                w_ptrs, mask=w_mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
        a_ptrs = tl.broadcast_to(
            a_base + offs_k[None, :] * stride_ak, (BLOCK_N, BLOCK_K)
        )
        a = tl.load(a_ptrs, mask=k_mask[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(w * a, axis=1)

    sc = tl.load(s_slot + offs_n * stride_sn, mask=n_mask, other=0.0).to(tl.float32)
    acc = acc * sc
    if MUL_ROUTED_WEIGHT:
        acc *= tl.load(topk_weights_ptr + token_id * stride_twm + route_k * stride_twk)
    tl.store(c_ptrs, acc.to(compute_type), mask=(route_id < total_routes) & n_mask)


@triton.jit
def _prefill_fp8_tensor_moe_kernel(
    a_ptr,  # [M, K] activation (bf16/fp16)
    w_ptr,  # [E, N, K] float8_e4m3fn
    s_ptr,  # [E, N] float32 per-row scale
    c_ptr,  # [M * top_k, N] output
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N,
    K,
    EM,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_we,
    stride_wn,
    stride_wk,
    stride_se,
    stride_sn,
    stride_cm,
    stride_cn,
    stride_tw,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
):
    """W8A16 grouped GEMM: casts FP8 weights to BF16/FP16 in-loop and runs exact FP32-acc MMA."""
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return

    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_rows = offs_token // top_k
    a_ptrs = a_ptr + (a_rows[:, None] * stride_am + offs_k[None, :] * stride_ak)
    slot = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    w_base = w_ptr + slot * stride_we + offs_bn[None, :] * stride_wn

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for kb in range(tl.cdiv(K, BLOCK_SIZE_K)):
        kmask = offs_k[None, :] < K - kb * BLOCK_SIZE_K
        a = tl.load(a_ptrs, mask=token_mask[:, None] & kmask, other=0.0)
        w_mask = offs_k[:, None] < K - kb * BLOCK_SIZE_K
        w_ptrs = w_base + offs_k[:, None] * stride_wk
        if w_ptr.dtype.element_ty == tl.uint8:
            w = e4m3_u8_to_f32(
                tl.load(w_ptrs, mask=w_mask, other=0, eviction_policy="evict_first")
            ).to(a.dtype)
        else:
            w = tl.load(
                w_ptrs, mask=w_mask, other=0.0, eviction_policy="evict_first"
            ).to(a.dtype)
        acc = tl.dot(a, w, acc)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        w_base += BLOCK_SIZE_K * stride_wk

    wsc = tl.load(s_ptr + slot * stride_se + offs_bn * stride_sn).to(tl.float32)
    acc = acc * wsc[None, :]
    if MUL_ROUTED_WEIGHT:
        mw = tl.load(
            topk_weights_ptr + offs_token * stride_tw, mask=token_mask, other=0.0
        )
        acc = acc * mw[:, None]

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    tl.store(
        c_ptrs,
        acc.to(compute_type),
        mask=token_mask[:, None] & (offs_cn[None, :] < N),
    )


def _apply_gated_cpu(
    h: torch.Tensor,
    activation: str,
    inter: int,
    alpha: float,
    limit: float,
) -> torch.Tensor:
    gate, up = h[..., :inter], h[..., inter:]
    if activation == "gelu":
        return torch.nn.functional.gelu(gate) * up
    if activation == "gelu_tanh":
        return torch.nn.functional.gelu(gate, approximate="tanh") * up
    if activation == "swigluoai":
        gate = gate.clamp(max=limit)
        return gate * torch.sigmoid(alpha * gate) * (up.clamp(-limit, limit) + 1.0)
    if activation == "swiglu_clamp":
        gate = gate.clamp(max=limit)
        return gate * torch.sigmoid(alpha * gate) * up.clamp(-limit, limit)
    return torch.nn.functional.silu(gate) * up


def _fused_experts_fp8_tensor_cpu(
    hidden_states: torch.Tensor,
    gate_up: torch.Tensor,
    gate_up_scale: torch.Tensor,
    down: torch.Tensor,
    down_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: str,
    act_alpha: float,
    act_limit: float,
) -> torch.Tensor:
    """Exact CPU reference for per-channel / per-tensor FP8 W8A16 MoE (handles inactive slot -1)."""
    M, H = hidden_states.shape
    top_k = topk_ids.shape[1]
    inter = gate_up.shape[1] // 2
    out = torch.zeros((M, H), dtype=torch.float32, device=hidden_states.device)
    xf = hidden_states.to(torch.float32)
    for t in range(M):
        for k in range(top_k):
            slot = int(topk_ids[t, k].item())
            if slot < 0:
                continue
            w13 = gate_up[slot].to(torch.float32) * gate_up_scale[slot].to(
                torch.float32
            ).unsqueeze(1)
            h = (w13 @ xf[t]).to(hidden_states.dtype).to(torch.float32)
            act = (
                _apply_gated_cpu(h, activation, inter, act_alpha, act_limit)
                .to(hidden_states.dtype)
                .to(torch.float32)
            )
            w2 = down[slot].to(torch.float32) * down_scale[slot].to(
                torch.float32
            ).unsqueeze(1)
            out[t] += float(topk_weights[t, k].item()) * (w2 @ act)
    return out.to(hidden_states.dtype)


def _decode_gemm(a, w, s, c, topk_weights, topk_ids, mul_routed_weight, a_row_is_route):
    M, top_k = topk_ids.shape
    N, K = w.shape[1], w.shape[2]
    total_routes = M * top_k
    w = e4m3_kernel_view(w)
    block_n = 16
    block_k = 128
    grid = (total_routes, triton.cdiv(N, block_n))
    _decode_fp8_tensor_moe_kernel[grid](
        a,
        w,
        s,
        c,
        topk_weights,
        topk_ids,
        total_routes,
        N,
        K,
        a.stride(0),
        a.stride(1),
        w.stride(0),
        w.stride(1),
        w.stride(2),
        s.stride(0),
        s.stride(1),
        c.stride(0),
        c.stride(1),
        c.stride(2),
        topk_weights.stride(0),
        topk_weights.stride(1),
        topk_ids.stride(0),
        topk_ids.stride(1),
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        TOP_K=top_k,
        A_ROW_IS_ROUTE=a_row_is_route,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        compute_type=_TL.get(c.dtype, tl.bfloat16),
        EVEN_K=K % block_k == 0,
        num_warps=4,
    )


def fused_experts_decode_fp8_tensor(
    hidden_states: torch.Tensor,
    gate_up: torch.Tensor,
    gate_up_scale: torch.Tensor,
    down: torch.Tensor,
    down_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: str = "silu",
    act_alpha: float = 1.0,
    act_limit: float = float("inf"),
) -> torch.Tensor:
    """Decode W8A16 inline-dequant per-channel/per-tensor FP8 MoE. CUDA-graph safe."""
    if not hidden_states.is_cuda:
        return _fused_experts_fp8_tensor_cpu(
            hidden_states,
            gate_up,
            gate_up_scale,
            down,
            down_scale,
            topk_weights,
            topk_ids,
            activation,
            act_alpha,
            act_limit,
        )
    from freetoken.kernel import moe_sum_reduce_triton
    from freetoken.layers import gated_act_and_mul

    M, H = hidden_states.shape
    top_k = topk_ids.shape[1]
    two_i = gate_up.shape[1]
    inter = two_i // 2
    dev, dt = hidden_states.device, hidden_states.dtype

    ic1 = torch.empty((M, top_k, two_i), device=dev, dtype=dt)
    _decode_gemm(
        hidden_states, gate_up, gate_up_scale, ic1, topk_weights, topk_ids, False, False
    )
    ic2 = torch.empty((M * top_k, inter), device=dev, dtype=dt)
    gated_act_and_mul(
        activation, ic1.view(-1, two_i), ic2, alpha=act_alpha, limit=act_limit
    )
    ic3 = torch.empty((M, top_k, H), device=dev, dtype=dt)
    _decode_gemm(ic2, down, down_scale, ic3, topk_weights, topk_ids, True, True)
    out = torch.empty_like(hidden_states)
    moe_sum_reduce_triton(ic3, out)
    return out


def _prefill_gemm(
    a,
    w,
    s,
    c,
    tw,
    sorted_ids,
    expert_ids,
    ntpp,
    num_valid,
    kernel_top_k,
    mul_routed_weight,
    cfg,
):
    N, K = w.shape[1], w.shape[2]
    EM = sorted_ids.shape[0]
    w = e4m3_kernel_view(w)
    grid = lambda META: (
        triton.cdiv(EM, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),
    )
    _prefill_fp8_tensor_moe_kernel[grid](
        a,
        w,
        s,
        c,
        tw,
        sorted_ids,
        expert_ids,
        ntpp,
        N,
        K,
        EM,
        num_valid,
        a.stride(0),
        a.stride(1),
        w.stride(0),
        w.stride(1),
        w.stride(2),
        s.stride(0),
        s.stride(1),
        c.stride(1),
        c.stride(2),
        tw.stride(0),
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        top_k=kernel_top_k,
        compute_type=_TL.get(c.dtype, tl.bfloat16),
        **cfg,
    )


def fused_experts_fp8_tensor(
    hidden_states: torch.Tensor,
    gate_up: torch.Tensor,
    gate_up_scale: torch.Tensor,
    down: torch.Tensor,
    down_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    num_experts: int,
    activation: str = "silu",
    act_alpha: float = 1.0,
    act_limit: float = float("inf"),
    *,
    has_inactive: bool = False,
) -> torch.Tensor:
    """Prefill W8A16 grouped GEMM for per-channel/per-tensor FP8 experts (exact FP32-acc BF16 MMA)."""
    if not hidden_states.is_cuda:
        return _fused_experts_fp8_tensor_cpu(
            hidden_states,
            gate_up,
            gate_up_scale,
            down,
            down_scale,
            topk_weights,
            topk_ids,
            activation,
            act_alpha,
            act_limit,
        )
    from freetoken.kernel import moe_sum_reduce_triton
    from freetoken.layers import gated_act_and_mul
    from freetoken.moe.fused import moe_align_block_size

    M, H = hidden_states.shape
    top_k = topk_ids.shape[1]
    two_i = gate_up.shape[1]
    inter = two_i // 2
    dev, dt = hidden_states.device, hidden_states.dtype

    from freetoken.kernel.nvfp4_moe import (
        l2_group_size_m_for_bytes,
        sm89_wave_tune_enabled,
    )

    l2_bytes = torch.cuda.get_device_properties(dev).L2_cache_size
    group_m = l2_group_size_m_for_bytes(l2_bytes, wave_tune=sm89_wave_tune_enabled())
    cfg = {
        "BLOCK_SIZE_M": 64 if M > 64 else 16,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": group_m,
        "num_warps": 8 if M > 64 else 4,
        "num_stages": 3,
    }

    sorted_ids, expert_ids, ntpp = moe_align_block_size(
        topk_ids, cfg["BLOCK_SIZE_M"], num_experts, has_inactive=has_inactive
    )
    tw = topk_weights.reshape(-1).contiguous()
    num_valid = topk_ids.numel()
    alloc = torch.zeros if has_inactive else torch.empty

    ic1 = alloc((M, top_k, two_i), device=dev, dtype=dt)
    _prefill_gemm(
        hidden_states,
        gate_up,
        gate_up_scale,
        ic1,
        tw,
        sorted_ids,
        expert_ids,
        ntpp,
        num_valid,
        top_k,
        False,
        cfg,
    )
    ic2 = torch.empty((M * top_k, inter), device=dev, dtype=dt)
    gated_act_and_mul(
        activation, ic1.view(-1, two_i), ic2, alpha=act_alpha, limit=act_limit
    )
    ic3 = alloc((M, top_k, H), device=dev, dtype=dt)
    _prefill_gemm(
        ic2,
        down,
        down_scale,
        ic3,
        tw,
        sorted_ids,
        expert_ids,
        ntpp,
        num_valid,
        1,
        True,
        cfg,
    )
    out = torch.empty_like(hidden_states)
    moe_sum_reduce_triton(ic3, out)
    return out


__all__ = [
    "_decode_fp8_tensor_moe_kernel",
    "_prefill_fp8_tensor_moe_kernel",
    "fused_experts_decode_fp8_tensor",
    "fused_experts_fp8_tensor",
]
