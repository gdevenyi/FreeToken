"""NVFP4 W4A16 MoE prefill GEMM for sm_89 (Ada Lovelace / RTX 40xx / L4).

Uses ampere.async_copy (cp.async) multi-stage SMEM rings for activations, packed weights and scales,
in-register e2m1 -> bf16 dequantization (fma.rn.bf16x2 + 4-lane butterfly shuffle transpose) directly
into DotOperandLayout(0, mma_v2, 2) with no decoded-weight SMEM staging, and ampere.mma_v2.
"""

from __future__ import annotations

import functools
from typing import Any

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy, mma_v2

from ..utils import e2m1x8_bf16x2, e2m1x8_f16x2, scale_bf16x2, scale_f16x2

# Gated activations fused into the sm_89 gate_up epilogue (matching gated_act_and_mul and sm120_w4a4).
ACTIVATIONS = {"silu": 0, "gelu_tanh": 1, "swigluoai": 2, "swiglu_clamp": 3}

# 4x4 transpose across each 4-lane group (lid = laneid & 3):
# input:  lid l holds (k_0..1, k_2..3, k_4..5, k_6..7) of word l (k = 8*l .. 8*l+7)
# output: lid l holds (k_{2l..2l+1}, k_{8+2l..9+2l}, k_{16+2l..17+2l}, k_{24+2l..25+2l})
# which matches two consecutive m16n8k16 DotOperandLayout(0, mma_v2, 2) K-slices with zero SMEM traffic.
_TRANSPOSE_4X4 = gl.constexpr("""
{
.reg .u32 lid, b1, b2, s0, s1, t0, t1, a0, a1, a2, a3;
.reg .pred p1, p2;
mov.u32 lid, %laneid;
and.b32 b1, lid, 1;
setp.ne.u32 p1, b1, 0;
selp.b32 s0, $4, $5, p1;
selp.b32 s1, $6, $7, p1;
shfl.sync.bfly.b32 t0, s0, 1, 0x1f, 0xffffffff;
shfl.sync.bfly.b32 t1, s1, 1, 0x1f, 0xffffffff;
selp.b32 a0, t0, $4, p1;
selp.b32 a1, $5, t0, p1;
selp.b32 a2, t1, $6, p1;
selp.b32 a3, $7, t1, p1;
and.b32 b2, lid, 2;
setp.ne.u32 p2, b2, 0;
selp.b32 s0, a0, a2, p2;
selp.b32 s1, a1, a3, p2;
shfl.sync.bfly.b32 t0, s0, 2, 0x1f, 0xffffffff;
shfl.sync.bfly.b32 t1, s1, 2, 0x1f, 0xffffffff;
selp.b32 $0, t0, a0, p2;
selp.b32 $1, t1, a1, p2;
selp.b32 $2, a2, t0, p2;
selp.b32 $3, a3, t1, p2;
}
""")


@gluon.jit
def _tile(t, num_pid_m, num_pid_n, GROUP_SIZE_M: gl.constexpr):
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    first_pid_m = (t // num_pid_in_group) * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((t % num_pid_in_group) % group_size_m)
    pid_n = (t % num_pid_in_group) // group_size_m
    return pid_m, pid_n


@gluon.jit
def _unpack_bf16x2(w):
    lo = (w & 0xFFFF).to(gl.uint16).to(gl.bfloat16, bitcast=True)
    hi = (w >> 16).to(gl.uint16).to(gl.bfloat16, bitcast=True)
    return gl.join(lo, hi)


@gluon.jit
def _unpack_f16x2(w):
    lo = (w & 0xFFFF).to(gl.uint16).to(gl.float16, bitcast=True)
    hi = (w >> 16).to(gl.uint16).to(gl.float16, bitcast=True)
    return gl.join(lo, hi)


@functools.cache
def _mma_and_decode_layouts(bn: int, num_warps: int, mma_warps_n: int):
    """Build mma_v2 layout and zero-SMEM register layouts for one 32-K slice (4 uint32 words, 2 uint8 scales)."""
    wm = num_warps // mma_warps_n
    mma = gl.NVMMADistributedLayout(
        version=[2, 0], warps_per_cta=[mma_warps_n, wm], instr_shape=[16, 8]
    )

    def bits(n: int) -> int:
        return n.bit_length() - 1

    # Warp bases matching NVMMADistributedLayout([mma_warps_n, wm]): low warp bits are wm (broadcast on N), high are wn
    warp_n = [[0, 0]] * bits(wm) + [[16 << i, 0] for i in range(bits(mma_warps_n))]
    row_cover = 16 * mma_warps_n
    reg_n = [[8, 0]] + [
        [row_cover << i, 0] for i in range(max(0, bits(bn) - bits(row_cover)))
    ]

    # Packed weight layout [BN, 2, 2] int32 for 32 K elements: dim 1 is scale (0..1), dim 2 is word in scale (0..1)
    # lid 0..3 -> (scale, word_in_scale) = word 0..3; gid 0..7 -> row 0..7
    w_reg = [[r[0], 0, 0] for r in reg_n]
    w_lane = [[0, 0, 1], [0, 1, 0], [1, 0, 0], [2, 0, 0], [4, 0, 0]]
    w_warp = [[w[0], 0, 0] for w in warp_n]
    lw3 = gl.DistributedLinearLayout(w_reg, w_lane, w_warp, [], [bn, 2, 2])
    lw2 = gl.DistributedLinearLayout(
        reg_n,
        [[0, 1], [0, 2], [1, 0], [2, 0], [4, 0]],
        warp_n,
        [],
        [bn, 4],
    )
    # SliceLayout(2, lw3) lets expand_dims(s2, 2) broadcast cleanly to lw3 with zero overhead
    ls = gl.SliceLayout(2, lw3)

    return mma, lw2, lw3, ls


SCALE_SMEM_LAYOUT = gl.constexpr(
    gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=8, rank=2)
)


@gluon.jit
def _prefill_nvfp4_moe_sm89_kernel(
    a_ptr,
    w_ptr,
    scale_ptr,
    global_ptr,
    c_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N,
    K,
    EM,
    num_valid_tokens,
    n_rows,
    kb16,
    ks4,
    stride_am,
    stride_ge,
    stride_cm,
    stride_tw,
    act_alpha,
    act_limit,
    BLOCK_SIZE_M: gl.constexpr,
    BLOCK_SIZE_N: gl.constexpr,
    BLOCK_SIZE_K: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
    STAGES: gl.constexpr,
    MMA_LAYOUT: gl.constexpr,
    W_LOAD_LAYOUT: gl.constexpr,
    W3_LAYOUT: gl.constexpr,
    S_LOAD_LAYOUT: gl.constexpr,
    MUL_ROUTED_WEIGHT: gl.constexpr,
    top_k: gl.constexpr,
    F16_ACC: gl.constexpr = False,
    GATED: gl.constexpr = False,
    ACT: gl.constexpr = 0,
    L2_EVICT_W: gl.constexpr = False,
    L2_KEEP_OUT: gl.constexpr = False,
):
    BM: gl.constexpr = BLOCK_SIZE_M
    BN: gl.constexpr = BLOCK_SIZE_N
    BK: gl.constexpr = BLOCK_SIZE_K
    KB: gl.constexpr = BK // 2
    KW: gl.constexpr = BK // 8
    KS: gl.constexpr = BK // 16
    K32: gl.constexpr = KW // 4
    H2: gl.constexpr = BN // 2
    NW: gl.constexpr = gl.num_warps()
    W_EVICT: gl.constexpr = "evict_first" if L2_EVICT_W else ""
    OUT_EVICT: gl.constexpr = "evict_last" if L2_KEEP_OUT else ""

    live_m = gl.cdiv(gl.load(num_tokens_post_padded_ptr), BM)
    num_pid_m = gl.cdiv(EM, BM)
    num_pid_n = gl.cdiv(N // 2, H2) if GATED else gl.cdiv(N, BN)
    pid_m, pid_n = _tile(gl.program_id(0), num_pid_m, num_pid_n, GROUP_SIZE_M)
    if pid_m >= live_m:
        return

    nk = K // BK
    slot = gl.load(expert_ids_ptr + pid_m)
    if GATED:
        w_row_gate = slot.to(gl.int64) * N + pid_n * H2
        w_row_up = w_row_gate + (N // 2)
        w_row0 = w_row_gate
    else:
        w_row0 = slot.to(gl.int64) * N + pid_n * BN
        w_row_gate = w_row0
        w_row_up = w_row0

    # Shared memory rings (no decoded-weight d_bufs); swizzle w_bufs to avoid 2-way bank conflicts on w32 loads
    A_IS_F16: gl.constexpr = a_ptr.dtype.element_ty == gl.float16
    X_DTYPE: gl.constexpr = gl.float16 if A_IS_F16 else gl.bfloat16
    x_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, BK], X_DTYPE)
    w_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BN, KB], gl.uint8)
    w32_layout: gl.constexpr = gl.NVMMASharedLayout(
        swizzle_byte_width=w_layout.swizzle_byte_width,
        element_bitwidth=32,
        rank=2,
    )
    x_bufs = gl.allocate_shared_memory(X_DTYPE, [STAGES, BM, BK], x_layout)
    w_bufs = gl.allocate_shared_memory(gl.uint8, [STAGES, BN, KB], w_layout)
    s_bufs = gl.allocate_shared_memory(gl.uint8, [STAGES, BN, KS], SCALE_SMEM_LAYOUT)
    w32_bufs = w_bufs._reinterpret(gl.int32, [STAGES, BN, KW], w32_layout)

    # cp.async layouts: 16-byte loads for x (8 bf16) and w (16 uint8); KS-byte (2/4/8) loads for scales
    x_k_threads: gl.constexpr = BK // 8
    xl: gl.constexpr = gl.BlockedLayout(
        [1, 8], [32 // x_k_threads, x_k_threads], [NW, 1], [1, 0]
    )
    w_k_threads: gl.constexpr = KB // 16
    wl: gl.constexpr = gl.BlockedLayout(
        [1, 16], [32 // w_k_threads, w_k_threads], [NW, 1], [1, 0]
    )
    s_vec: gl.constexpr = 4 if KS <= 4 else 8
    s_k_threads: gl.constexpr = max(1, KS // s_vec)
    sl: gl.constexpr = gl.BlockedLayout(
        [1, s_vec], [32 // s_k_threads, s_k_threads], [NW, 1], [1, 0]
    )

    # Activation pointers
    offs_xm = pid_m * BM + gl.arange(0, BM, layout=gl.SliceLayout(1, xl))
    tok = gl.load(sorted_token_ids_ptr + offs_xm)
    x_tok_mask = (tok < num_valid_tokens)[:, None]
    x_rows = (tok // top_k).to(gl.int64) * stride_am
    x_cols = gl.arange(0, BK, layout=gl.SliceLayout(0, xl))
    x_ptrs = a_ptr + x_rows[:, None] + x_cols[None, :]

    # Packed weight pointers (kb16 * 16 tells the compiler every row is 16-byte aligned for cp.async)
    r_w = gl.arange(0, BN, layout=gl.SliceLayout(1, wl))
    if GATED:
        w_half_col = gl.where(r_w < H2, r_w, r_w - H2)
        w_rows = gl.where(r_w < H2, w_row_gate + r_w, w_row_up + (r_w - H2))
        w_row_ok = ((pid_n * H2 + w_half_col < (N // 2)) & (w_rows < n_rows))[:, None]
    else:
        w_rows = w_row0 + r_w
        w_row_ok = (w_rows < n_rows)[:, None]
    w_cols = gl.arange(0, KB, layout=gl.SliceLayout(0, wl))
    w_ptrs = w_ptr + w_rows[:, None] * (kb16.to(gl.int64) * 16) + w_cols[None, :]

    # Scale pointers (ks4 * 4 tells the compiler every row is 4-byte aligned for cp.async)
    r_s = gl.arange(0, BN, layout=gl.SliceLayout(1, sl))
    if GATED:
        s_half_col = gl.where(r_s < H2, r_s, r_s - H2)
        s_rows = gl.where(r_s < H2, w_row_gate + r_s, w_row_up + (r_s - H2))
        s_row_ok = ((pid_n * H2 + s_half_col < (N // 2)) & (s_rows < n_rows))[:, None]
    else:
        s_rows = w_row0 + r_s
        s_row_ok = (s_rows < n_rows)[:, None]
    s_cols = gl.arange(0, KS, layout=gl.SliceLayout(0, sl))
    s_ptrs = scale_ptr + s_rows[:, None] * (ks4.to(gl.int64) * 4) + s_cols[None, :]

    # Prologue: fill STAGES - 1 slots
    for st in gl.static_range(STAGES - 1):
        valid_k = st < nk
        async_copy.async_load(
            x_bufs.index(st), x_ptrs + st * BK, mask=x_tok_mask & valid_k
        )
        async_copy.async_load(
            w_bufs.index(st),
            w_ptrs + st * KB,
            mask=w_row_ok & valid_k,
            eviction_policy=W_EVICT,
        )
        async_copy.async_load(
            s_bufs.index(st),
            s_ptrs + st * KS,
            mask=s_row_ok & valid_k,
            eviction_policy=W_EVICT,
        )
        async_copy.commit_group()

    al: gl.constexpr = gl.DotOperandLayout(0, MMA_LAYOUT, 2)
    bl: gl.constexpr = gl.DotOperandLayout(1, MMA_LAYOUT, 2)
    acc = gl.zeros([BN, BM], gl.float32, MMA_LAYOUT)

    for kk in range(nk):
        # Prefetch stage kk + STAGES - 1
        pk = kk + STAGES - 1
        ps = pk % STAGES
        if pk < nk:
            async_copy.async_load(x_bufs.index(ps), x_ptrs + pk * BK, mask=x_tok_mask)
            async_copy.async_load(
                w_bufs.index(ps),
                w_ptrs + pk * KB,
                mask=w_row_ok,
                eviction_policy=W_EVICT,
            )
            async_copy.async_load(
                s_bufs.index(ps),
                s_ptrs + pk * KS,
                mask=s_row_ok,
                eviction_policy=W_EVICT,
            )
        async_copy.commit_group()
        async_copy.wait_group(STAGES - 1)

        cs = kk % STAGES
        # Decode and issue mma_v2 one 32-K slice at a time to halve live decode registers and prevent spills.
        # In F16_ACC mode, accumulate each 64-K sub-tile (2 x K=32 slices) in FP16 tensor-core MMA
        # with 2^-9 weight prescaling (max |w| = 5.25), then promote once to the FP32 outer accumulator:
        # halves fp16->fp32 conversion overhead vs K=32 while keeping 4x overflow headroom.
        if F16_ACC:
            hacc = gl.zeros([BN, BM], gl.float16, MMA_LAYOUT)
            for k32 in gl.static_range(K32):
                if k32 % 2 == 0:
                    hacc = gl.zeros([BN, BM], gl.float16, MMA_LAYOUT)
                q = gl.reshape(
                    w32_bufs.index(cs).slice(k32 * 4, 4, dim=1).load(W_LOAD_LAYOUT),
                    [BN, 2, 2],
                ).to(gl.uint32, bitcast=True)
                q = gl.convert_layout(q, W3_LAYOUT, assert_trivial=True)
                s = s_bufs.index(cs).slice(k32 * 2, 2, dim=1).load(S_LOAD_LAYOUT)
                s2 = gl.expand_dims(scale_f16x2(s), 2)
                w0, w1, w2, w3 = e2m1x8_f16x2(q, s2)
                r0, r1, r2, r3 = gl.inline_asm_elementwise(
                    _TRANSPOSE_4X4,
                    "=r,=r,=r,=r,r,r,r,r",
                    [w0, w1, w2, w3],
                    dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32),
                    is_pure=True,
                    pack=1,
                )
                p = gl.reshape(gl.join(gl.join(r0, r2), gl.join(r1, r3)), [BN, 4, 4])
                a_f16 = gl.reshape(gl.permute(_unpack_f16x2(p), (0, 2, 1, 3)), [BN, 32])
                a = gl.convert_layout(a_f16, al, assert_trivial=True)
                b_raw = (
                    x_bufs.index(cs).slice(k32 * 32, 32, dim=1).permute((1, 0)).load(bl)
                )
                b = b_raw if A_IS_F16 else b_raw.to(gl.float16)
                hacc = mma_v2(a, b, hacc)
                if k32 % 2 == 1 or k32 == K32 - 1:
                    acc = acc + hacc.to(gl.float32)
        else:
            for k32 in gl.static_range(K32):
                q = gl.reshape(
                    w32_bufs.index(cs).slice(k32 * 4, 4, dim=1).load(W_LOAD_LAYOUT),
                    [BN, 2, 2],
                ).to(gl.uint32, bitcast=True)
                q = gl.convert_layout(q, W3_LAYOUT, assert_trivial=True)
                s = s_bufs.index(cs).slice(k32 * 2, 2, dim=1).load(S_LOAD_LAYOUT)
                s2 = gl.expand_dims(scale_bf16x2(s), 2)
                w0, w1, w2, w3 = e2m1x8_bf16x2(q, s2, NATIVE_BF16_MUL=False)
                r0, r1, r2, r3 = gl.inline_asm_elementwise(
                    _TRANSPOSE_4X4,
                    "=r,=r,=r,=r,r,r,r,r",
                    [w0, w1, w2, w3],
                    dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32),
                    is_pure=True,
                    pack=1,
                )
                # Assemble [BN, 4_lid, 4_r, 2_bf16] -> permute to [BN, 4_r, 4_lid, 2_bf16] -> [BN, 32]
                p = gl.reshape(gl.join(gl.join(r0, r2), gl.join(r1, r3)), [BN, 4, 4])
                a_bf16 = gl.reshape(
                    gl.permute(_unpack_bf16x2(p), (0, 2, 1, 3)), [BN, 32]
                )
                a = gl.convert_layout(a_bf16, al, assert_trivial=True)
                b = x_bufs.index(cs).slice(k32 * 32, 32, dim=1).permute((1, 0)).load(bl)
                acc = mma_v2(a, b, acc)

    async_copy.wait_group(0)

    # Coalesced epilogue store
    out_l: gl.constexpr = gl.BlockedLayout(
        [8, 1], [BN // 8, 32 * 8 // BN], [1, NW], [0, 1]
    )
    acc_out = gl.convert_layout(acc, out_l)
    # 512 undoes the 2^-9 in F16_ACC (e2m1*2^-14 * scale*2^5); 256 undoes the 2^-8 in BF16
    SCALE_UNDO: gl.constexpr = 512.0 if F16_ACC else 256.0
    if GATED:
        r_out = gl.arange(0, BN, layout=gl.SliceLayout(1, out_l))
        half_col = gl.where(r_out < H2, r_out, r_out - H2)
        col_g = gl.where(
            r_out < H2, pid_n * H2 + r_out, (N // 2) + pid_n * H2 + (r_out - H2)
        )
        n_mask_g = (pid_n * H2 + half_col < (N // 2)) & (col_g < N)
        g = gl.load(
            global_ptr + slot.to(gl.int64) * stride_ge + col_g, mask=n_mask_g, other=0.0
        ).to(gl.float32)
        acc_out = acc_out * (g * SCALE_UNDO)[:, None]
        # Stage gate/up halves as bf16 (matches separate ic1 -> gated_act_and_mul rounding)
        h_l: gl.constexpr = gl.SwizzledSharedLayout(8, 1, 8, [0, 1])
        h_s = gl.allocate_shared_memory(
            gl.bfloat16, [BN, BM], h_l, acc_out.to(gl.bfloat16)
        )
        epi_l: gl.constexpr = gl.BlockedLayout(
            [8, 1], [H2 // 8, 32 * 8 // H2], [1, NW], [0, 1]
        )
        gate = h_s.slice(0, H2).load(epi_l).to(gl.float32)
        up = h_s.slice(H2, H2).load(epi_l).to(gl.float32)
        if ACT == 1:
            inner = 0.7978845608028654 * (gate + 0.044715 * gate * gate * gate)
            h = 0.5 * gate * (2.0 - 2.0 / (gl.exp(2.0 * inner) + 1.0)) * up
        elif ACT == 2 or ACT == 3:
            gate = gl.minimum(gate, act_limit)
            up = gl.minimum(gl.maximum(up, -act_limit), act_limit)
            if ACT == 2:
                up = up + 1.0
            h = gate / (1.0 + gl.exp(-gate * act_alpha)) * up
        else:
            h = gate / (1.0 + gl.exp(-gate)) * up
        offs_n_out = pid_n * H2 + gl.arange(0, H2, layout=gl.SliceLayout(1, epi_l))
        offs_t_out = pid_m * BM + gl.arange(0, BM, layout=gl.SliceLayout(0, epi_l))
        route_out = gl.load(sorted_token_ids_ptr + offs_t_out)
        route_mask_out = route_out < num_valid_tokens
        n_mask_out = offs_n_out < (N // 2)
        c_ptrs = (
            c_ptr + route_out.to(gl.int64)[None, :] * stride_cm + offs_n_out[:, None]
        )
        gl.store(
            c_ptrs,
            h.to(c_ptr.dtype.element_ty),
            mask=route_mask_out[None, :] & n_mask_out[:, None],
            eviction_policy=OUT_EVICT,
        )
    else:
        offs_n = pid_n * BN + gl.arange(0, BN, layout=gl.SliceLayout(1, out_l))
        offs_t = pid_m * BM + gl.arange(0, BM, layout=gl.SliceLayout(0, out_l))
        route = gl.load(sorted_token_ids_ptr + offs_t)
        route_mask = route < num_valid_tokens
        n_mask = offs_n < N
        g = gl.load(
            global_ptr + slot.to(gl.int64) * stride_ge + offs_n, mask=n_mask, other=0.0
        ).to(gl.float32)
        acc_out = acc_out * (g * SCALE_UNDO)[:, None]
        if MUL_ROUTED_WEIGHT:
            wt = gl.load(
                topk_weights_ptr + route * stride_tw, mask=route_mask, other=0.0
            )
            acc_out = acc_out * wt[None, :]
        c_ptrs = c_ptr + route.to(gl.int64)[None, :] * stride_cm + offs_n[:, None]
        gl.store(
            c_ptrs,
            acc_out.to(c_ptr.dtype.element_ty),
            mask=route_mask[None, :] & n_mask[:, None],
            eviction_policy=OUT_EVICT,
        )


def supports(
    a: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor, c: torch.Tensor
) -> bool:
    """Whether :func:`prefill_gemm` can run this GEMM on an sm_89 GPU."""
    K = packed.shape[2] * 2
    return (
        a.dtype in (torch.bfloat16, torch.float16)
        and K % 64 == 0
        and packed.is_contiguous()
        and scale.is_contiguous()
        and c.is_contiguous()
        and packed.data_ptr() % 16 == 0
        and scale.data_ptr() % 4 == 0
        and a.stride(1) == 1
        and a.stride(0) % 8 == 0
        and a.data_ptr() % 16 == 0
    )


def prefill_gemm(
    a: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    glob: torch.Tensor,
    c: torch.Tensor,
    topk_weights_flat: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    num_valid_tokens: int,
    top_k: int,
    mul_routed_weight: bool,
    cfg: dict[str, Any],
) -> None:
    """Launch the sm_89 Gluon prefill GEMM with tile/pipeline constexprs in ``cfg``."""
    S, N, KB = packed.shape
    K = KB * 2
    BM, BN, BK = cfg["BLOCK_SIZE_M"], cfg["BLOCK_SIZE_N"], cfg["BLOCK_SIZE_K"]
    num_warps = cfg["num_warps"]
    mma_warps_n = cfg["MMA_WARPS_N"]
    mma, lw2, lw3, ls = _mma_and_decode_layouts(BN, num_warps, mma_warps_n)
    gated = bool(cfg.get("GATED", False))
    act_name = cfg.get("ACT", "silu")
    act_id = ACTIVATIONS[act_name] if isinstance(act_name, str) else int(act_name)
    act_alpha = float(cfg.get("ACT_ALPHA", 1.702))
    act_limit = float(cfg.get("ACT_LIMIT", 7.0))
    f16_acc = bool(cfg.get("F16_ACC", False))
    l2_evict_w = bool(cfg.get("L2_EVICT_W", False))
    l2_keep_out = bool(cfg.get("L2_KEEP_OUT", False))
    num_pid_n = triton.cdiv(N // 2, BN // 2) if gated else triton.cdiv(N, BN)
    max_tiles = triton.cdiv(sorted_ids.shape[0], BM) * num_pid_n
    _prefill_nvfp4_moe_sm89_kernel[(max_tiles,)](
        a,
        packed.view(S * N, KB),
        scale.view(torch.uint8).view(S * N, K // 16),
        glob,
        c,
        topk_weights_flat,
        sorted_ids,
        expert_ids,
        num_tokens_post_padded,
        N,
        K,
        sorted_ids.shape[0],
        num_valid_tokens,
        S * N,
        K // 32,
        K // 64,
        a.stride(0),
        glob.stride(0),
        c.stride(1),
        topk_weights_flat.stride(0),
        act_alpha,
        act_limit,
        BLOCK_SIZE_M=BM,
        BLOCK_SIZE_N=BN,
        BLOCK_SIZE_K=BK,
        GROUP_SIZE_M=cfg["GROUP_SIZE_M"],
        STAGES=cfg["STAGES"],
        MMA_LAYOUT=mma,
        W_LOAD_LAYOUT=lw2,
        W3_LAYOUT=lw3,
        S_LOAD_LAYOUT=ls,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        top_k=top_k,
        F16_ACC=f16_acc,
        GATED=gated,
        ACT=act_id,
        L2_EVICT_W=l2_evict_w,
        L2_KEEP_OUT=l2_keep_out,
        num_warps=num_warps,
    )
