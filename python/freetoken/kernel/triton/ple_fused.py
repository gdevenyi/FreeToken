"""Fused PLELayer decode and verify Triton kernel for Qwen3.8-Flash-Next / Qwen4-35B-A3B.

Collapses the ~15-20 eager PyTorch ops after ``key_proj`` / ``value_proj`` in
``PLELayer.forward`` into ONE SM89-compatible Triton kernel launch (CUDA-graph safe,
zero Hopper/Blackwell PTX):

    key    = grouped_gemma_rmsnorm(key_raw, w_key, eps)
    query  = grouped_gemma_rmsnorm(R, w_query, eps)
    u      = <key_h, query_h> / sqrt(D)
    gate   = sigmoid(sign(u) * sqrt(max(|u|, 1e-6)))
    gated  = gate * value
    x      = grouped_gemma_rmsnorm(gated, w_conv, eps)
    conv   = silu(dilated_depthwise_conv1d([state | x], conv_w))
    delta  = gated + conv

Matches the unfused ``PLELayer.forward`` rounding boundaries and uses the IDENTICAL
reduction tree for both ``T=1`` decode and ``T=3..16`` verify windows (verify-window
norm parity, ``KL=0.0``).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

MAX_FUSED_HIDDEN = 4096
MAX_FUSED_VERIFY_ROWS = 16


def can_use_ple_fused(hidden_size: int, rows: int = 1) -> bool:
    """True if this stream width and verify row count fit the single-CTA fused kernel."""
    return 0 < hidden_size <= MAX_FUSED_HIDDEN and 1 <= rows <= MAX_FUSED_VERIFY_ROWS


@triton.jit
def _ple_fused_decode_verify_kernel(
    key_raw_ptr,
    value_ptr,
    r_ptr,
    w_key_ptr,
    w_query_ptr,
    w_conv_ptr,
    conv_w_ptr,
    states_ptr,
    hist_ptr,
    state_slots_ptr,
    fresh_slots_ptr,
    out_ptr,
    stride_k,
    stride_v,
    stride_r,
    stride_o,
    stride_cw_c,
    stride_cw_k,
    stride_s_slot,
    stride_s_c,
    stride_s_t,
    stride_h_b,
    stride_h_c,
    stride_h_t,
    rows,
    eps,
    inv_sqrt_d,
    HC: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    K_SIZE: tl.constexpr,
    DILATION: tl.constexpr,
    STATE_LEN: tl.constexpr,
    IS_VERIFY: tl.constexpr,
    HAS_FRESH: tl.constexpr,
):
    """One program per (batch_req b, hc_stream h), covering all D channels in registers."""
    b = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)

    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    ch = h * D + offs

    # Hoist per-stream norm weights outside the token loop.
    wk = tl.load(w_key_ptr + ch, mask=mask, other=0.0).to(tl.float32)
    wq = tl.load(w_query_ptr + ch, mask=mask, other=0.0).to(tl.float32)
    wc = tl.load(w_conv_ptr + ch, mask=mask, other=0.0).to(tl.float32)

    slot = tl.load(state_slots_ptr + b).to(tl.int64)
    is_fresh = False
    if HAS_FRESH:
        is_fresh = tl.load(fresh_slots_ptr + b) != 0

    io_ty = out_ptr.dtype.element_ty
    st_ty = states_ptr.dtype.element_ty

    # Verify mode copies live state into read-write scratch history first (leaving live states untouched).
    if IS_VERIFY:
        h_ty = hist_ptr.dtype.element_ty
        for j in tl.static_range(STATE_LEN):
            if HAS_FRESH and is_fresh:
                s_val = tl.zeros([BLOCK_D], dtype=h_ty)
            else:
                s_val = tl.load(
                    states_ptr
                    + slot * stride_s_slot
                    + ch * stride_s_c
                    + j * stride_s_t,
                    mask=mask,
                    other=0.0,
                ).to(h_ty)
            tl.store(
                hist_ptr + b * stride_h_b + ch * stride_h_c + j * stride_h_t,
                s_val,
                mask=mask,
            )

    for t in range(0, rows):
        tok = b * rows + t
        k_raw = tl.load(key_raw_ptr + tok * stride_k + ch, mask=mask, other=0.0).to(
            tl.float32
        )
        q_raw = tl.load(r_ptr + tok * stride_r + ch, mask=mask, other=0.0).to(
            tl.float32
        )
        val = tl.load(value_ptr + tok * stride_v + offs, mask=mask, other=0.0).to(
            tl.float32
        )

        # GroupedPlusOneRMSNorm (exact FMA matching grouped_gemma_rmsnorm + io_ty boundary)
        rrms_k = tl.rsqrt(tl.sum(k_raw * k_raw, axis=0) / D + eps)
        kn = k_raw * rrms_k
        kn = (kn + kn * wk).to(io_ty).to(tl.float32)

        rrms_q = tl.rsqrt(tl.sum(q_raw * q_raw, axis=0) / D + eps)
        qn = q_raw * rrms_q
        qn = (qn + qn * wq).to(io_ty).to(tl.float32)

        # Signed-sqrt sigmoid gate in fp32 (verify-invariant across T=1 and T=3..16)
        dot = tl.sum(kn * qn, axis=0) * inv_sqrt_d
        abs_dot = tl.abs(dot)
        clamped = tl.maximum(abs_dot, 1e-6)
        sq = tl.sqrt(clamped)
        ss = tl.where(dot > 0.0, sq, tl.where(dot < 0.0, -sq, 0.0))
        gate = tl.sigmoid(ss).to(io_ty).to(tl.float32)

        gated = (gate * val).to(io_ty)
        gated_f = gated.to(tl.float32)

        # norm_conv(gated)
        rrms_c = tl.rsqrt(tl.sum(gated_f * gated_f, axis=0) / D + eps)
        xc_f = gated_f * rrms_c
        xc = (xc_f + xc_f * wc).to(io_ty)
        xc_f32 = xc.to(tl.float32)

        # Dilated depthwise causal conv1d
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        if IS_VERIFY:
            h_ty = hist_ptr.dtype.element_ty
            tl.store(
                hist_ptr
                + b * stride_h_b
                + ch * stride_h_c
                + (STATE_LEN + t) * stride_h_t,
                xc.to(h_ty),
                mask=mask,
            )
            for k_idx in tl.static_range(K_SIZE - 1):
                tap = tl.load(
                    hist_ptr
                    + b * stride_h_b
                    + ch * stride_h_c
                    + (t + k_idx * DILATION) * stride_h_t,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                cw = tl.load(
                    conv_w_ptr + ch * stride_cw_c + k_idx * stride_cw_k,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                acc += tap * cw
        else:
            for k_idx in tl.static_range(K_SIZE - 1):
                if HAS_FRESH and is_fresh:
                    tap = tl.zeros([BLOCK_D], dtype=tl.float32)
                else:
                    tap = tl.load(
                        states_ptr
                        + slot * stride_s_slot
                        + ch * stride_s_c
                        + (k_idx * DILATION) * stride_s_t,
                        mask=mask,
                        other=0.0,
                    ).to(tl.float32)
                cw = tl.load(
                    conv_w_ptr + ch * stride_cw_c + k_idx * stride_cw_k,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                acc += tap * cw

            # Roll live conv state in place (ascending j reads j+1 before writing j)
            for j in tl.static_range(STATE_LEN - 1):
                if HAS_FRESH and is_fresh:
                    nxt = tl.zeros([BLOCK_D], dtype=st_ty)
                else:
                    nxt = tl.load(
                        states_ptr
                        + slot * stride_s_slot
                        + ch * stride_s_c
                        + (j + 1) * stride_s_t,
                        mask=mask,
                        other=0.0,
                    )
                tl.store(
                    states_ptr
                    + slot * stride_s_slot
                    + ch * stride_s_c
                    + j * stride_s_t,
                    nxt,
                    mask=mask,
                )
            tl.store(
                states_ptr
                + slot * stride_s_slot
                + ch * stride_s_c
                + (STATE_LEN - 1) * stride_s_t,
                xc.to(st_ty),
                mask=mask,
            )

        cw_last = tl.load(
            conv_w_ptr + ch * stride_cw_c + (K_SIZE - 1) * stride_cw_k,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        acc += xc_f32 * cw_last

        acc_io = acc.to(io_ty).to(tl.float32)
        conv_out = (acc_io * tl.sigmoid(acc_io)).to(io_ty)
        delta = (gated_f + conv_out.to(tl.float32)).to(io_ty)
        tl.store(out_ptr + tok * stride_o + ch, delta, mask=mask)


def ple_fused_decode_verify(
    key_raw: torch.Tensor,
    value: torch.Tensor,
    R: torch.Tensor,
    w_key: torch.Tensor,
    w_query: torch.Tensor,
    w_conv: torch.Tensor,
    conv_w: torch.Tensor,
    states: torch.Tensor,
    state_slots: torch.Tensor,
    *,
    hc_count: int,
    hidden_size: int,
    dilation: int,
    eps: float,
    is_verify: bool = False,
    verify_history: torch.Tensor | None = None,
    fresh_slots: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-kernel fused PLE gate + norm + dilated conv + state roll for decode & verify."""
    assert R.is_cuda, "ple_fused_decode_verify requires CUDA tensors"
    total, width = R.shape
    assert width == hc_count * hidden_size
    bs = int(state_slots.numel())
    assert bs > 0 and total % bs == 0
    rows = total // bs
    if not is_verify:
        assert rows == 1
    else:
        assert verify_history is not None
    cw2 = conv_w.squeeze(1) if conv_w.ndim == 3 else conv_w
    k_size = int(cw2.shape[-1])
    state_len = (k_size - 1) * dilation
    assert states.shape[-1] == state_len

    out = torch.empty_like(R)
    block_d = triton.next_power_of_2(hidden_size)
    num_warps = 8 if block_d >= 2048 else (4 if block_d >= 512 else 2)
    hist_arg = verify_history if verify_history is not None else states
    fresh_arg = fresh_slots if fresh_slots is not None else state_slots

    _ple_fused_decode_verify_kernel[(bs, hc_count)](
        key_raw,
        value,
        R,
        w_key,
        w_query,
        w_conv,
        cw2,
        states,
        hist_arg,
        state_slots,
        fresh_arg,
        out,
        key_raw.stride(0),
        value.stride(0),
        R.stride(0),
        out.stride(0),
        cw2.stride(0),
        cw2.stride(1),
        states.stride(0),
        states.stride(1),
        states.stride(2),
        hist_arg.stride(0),
        hist_arg.stride(1),
        hist_arg.stride(2),
        rows,
        float(eps),
        float(1.0 / math.sqrt(hidden_size)),
        HC=hc_count,
        D=hidden_size,
        BLOCK_D=block_d,
        K_SIZE=k_size,
        DILATION=dilation,
        STATE_LEN=state_len,
        IS_VERIFY=is_verify,
        HAS_FRESH=fresh_slots is not None,
        num_warps=num_warps,
        num_stages=1,
    )
    return out


def ple_fused_reference(
    key_raw: torch.Tensor,
    value: torch.Tensor,
    R: torch.Tensor,
    w_key: torch.Tensor,
    w_query: torch.Tensor,
    w_conv: torch.Tensor,
    conv_w: torch.Tensor,
    states: torch.Tensor,
    state_slots: torch.Tensor,
    *,
    hc_count: int,
    hidden_size: int,
    dilation: int,
    eps: float,
    is_verify: bool = False,
    verify_history: torch.Tensor | None = None,
    fresh_slots: torch.Tensor | None = None,
) -> torch.Tensor:
    """CPU/reference implementation matching ``ple_fused_decode_verify`` op-for-op."""
    total = R.shape[0]
    bs = int(state_slots.numel())
    rows = total // bs
    cw2 = (conv_w.squeeze(1) if conv_w.ndim == 3 else conv_w).float()
    k_size = cw2.shape[-1]
    state_len = (k_size - 1) * dilation
    dtype = R.dtype

    def _norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float().view(-1, hc_count, hidden_size)
        rrms = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        y = xf * rrms
        y = y + y * w.float().view(1, hc_count, hidden_size)
        return y.flatten(-2).to(dtype)

    kn = _norm(key_raw, w_key).float().view(-1, hc_count, hidden_size)
    qn = _norm(R, w_query).float().view(-1, hc_count, hidden_size)
    dot = (kn * qn).sum(-1, keepdim=True) / math.sqrt(hidden_size)
    ss = dot.sign() * dot.abs().clamp_min(1e-6).sqrt()
    gate = torch.sigmoid(ss).to(dtype)
    gated = (gate * value.unsqueeze(-2)).flatten(-2)
    xc = _norm(gated, w_conv)

    st = states.index_select(0, state_slots).to(dtype)
    if fresh_slots is not None:
        st = torch.where(fresh_slots.view(-1, 1, 1), torch.zeros_like(st), st)

    if is_verify:
        assert verify_history is not None
        hist = verify_history[:bs, :, : state_len + rows]
        hist[..., :state_len].copy_(st)
        hist[..., state_len:].copy_(xc.view(bs, rows, -1).transpose(1, 2))
        outs = []
        for t in range(rows):
            acc = torch.zeros(
                (bs, hc_count * hidden_size), dtype=torch.float32, device=R.device
            )
            for k_idx in range(k_size - 1):
                acc = acc + hist[:, :, t + k_idx * dilation].float() * cw2[:, k_idx]
            acc = acc + hist[:, :, state_len + t].float() * cw2[:, k_size - 1]
            outs.append(F.silu(acc.to(dtype)))
        conv_out = torch.stack(outs, dim=1).reshape(total, -1)
    else:
        acc = torch.zeros(
            (bs, hc_count * hidden_size), dtype=torch.float32, device=R.device
        )
        for k_idx in range(k_size - 1):
            acc = acc + st[:, :, k_idx * dilation].float() * cw2[:, k_idx]
        acc = acc + xc.float() * cw2[:, k_size - 1]
        new_st = torch.cat([st[..., 1:], xc.unsqueeze(-1)], dim=-1)
        states.index_copy_(0, state_slots, new_st.to(states.dtype))
        conv_out = F.silu(acc.to(dtype))
    return gated + conv_out


__all__ = [
    "MAX_FUSED_HIDDEN",
    "MAX_FUSED_VERIFY_ROWS",
    "can_use_ple_fused",
    "ple_fused_decode_verify",
    "ple_fused_reference",
]
