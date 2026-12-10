"""Triton kernels of the DFlash 2 draft block: attention over the per-request KV ring, grouped 2-tap convolution, fused conv+residual+norm, max-len guarded RoPE/KV store, and 1-launch committed block packing."""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl
from freetoken.env import ENV
from freetoken.spec.gumbel import _philox_gumbel_u32


def dflash_fused_conv_norm_enabled() -> bool:
    """Whether ``FREETOKEN_DFLASH_FUSED_CONV_NORM`` is active (default True)."""
    raw = os.getenv("FREETOKEN_DFLASH_FUSED_CONV_NORM")
    if raw is not None and raw.strip():
        return raw.strip().lower() in ("1", "true", "yes", "on")
    return bool(ENV.DFLASH_FUSED_CONV_NORM.value)


def dflash_fused_commit_enabled() -> bool:
    """Whether ``FREETOKEN_DFLASH_FUSED_COMMIT`` is active (default True)."""
    raw = os.getenv("FREETOKEN_DFLASH_FUSED_COMMIT")
    if raw is not None and raw.strip():
        return raw.strip().lower() in ("1", "true", "yes", "on")
    return bool(ENV.DFLASH_FUSED_COMMIT.value)


def dflash_gsub() -> int:
    """Resolve ``FREETOKEN_DFLASH_GSUB`` (default 4 for sm_89 zero-spill G_SUB=4; 0 disables split)."""
    raw = os.getenv("FREETOKEN_DFLASH_GSUB")
    if raw is not None and raw.strip():
        return max(0, int(raw.strip()))
    return max(0, int(ENV.DFLASH_GSUB.value))


def ring_attn_subgroups(group: int) -> tuple[int, int]:
    """Return ``(g_sub, g_splits)`` splitting ``group`` query heads per KV head for sm_89 register safety.

    With ``G_SUB = 4`` (TensorFold ``653fb3065``), Qwen3.8/Qwen4 ``GROUP = 8`` splits into
    ``2`` sub-groups of ``4`` heads, cutting ``BLOCK_M`` in half (``64 -> 32`` at ``block=8``)
    so the accumulator tile stays in registers with zero spills while doubling CTA occupancy.
    """
    gsub = dflash_gsub()
    if gsub > 0 and group > gsub and group % gsub == 0:
        return gsub, group // gsub
    return group, 1


@triton.jit
def _ring_attn_split_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    rows_ptr,
    starts_ptr,
    o_ptr,
    m_ptr,
    l_ptr,
    layer,
    num_rows,
    ring_len,
    window,
    max_pos,
    scale,
    NUM_KV_HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    G_SUB: tl.constexpr,
    G_SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KEYS_PER_SPLIT: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    pid = tl.program_id(0)
    split = tl.program_id(1)
    num_splits = tl.num_programs(1)
    kv_pid = pid // G_SPLITS
    g_split = pid % G_SPLITS
    g0 = g_split * G_SUB
    b = kv_pid // NUM_KV_HEADS
    kvh = kv_pid % NUM_KV_HEADS
    row = tl.load(rows_ptr + b)
    start = tl.load(starts_ptr + b)

    m_idx = tl.arange(0, BLOCK_M)
    g = m_idx // BLOCK
    j = m_idx % BLOCK
    m_ok = m_idx < G_SUB * BLOCK
    d = tl.arange(0, HEAD_DIM)
    q_off = ((b * BLOCK + j) * (NUM_KV_HEADS * GROUP) + kvh * GROUP + g0 + g) * HEAD_DIM
    q = tl.load(q_ptr + q_off[:, None] + d[None, :], mask=m_ok[:, None], other=0.0)

    top = start + BLOCK - 1
    # a query at start+j sees positions > start+j-window (sliding window), and only ones that hold context
    lo = tl.maximum(start + j - window + 1, 0)
    base = (layer * num_rows + row) * ring_len
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    for n0 in range(0, KEYS_PER_SPLIT, BLOCK_N):
        slot = split * KEYS_PER_SPLIT + n0 + tl.arange(0, BLOCK_N)
        s_ok = slot < ring_len
        # % keeps the dividend's sign; slots past top give a negative dividend early in a sequence
        pos = top - ((top - slot) % ring_len + ring_len) % ring_len
        kv_off = ((base + slot) * NUM_KV_HEADS + kvh) * HEAD_DIM
        k = tl.load(k_ptr + kv_off[:, None] + d[None, :], mask=s_ok[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k)) * scale
        keep = s_ok[None, :] & (pos[None, :] >= lo[:, None]) & (pos[None, :] < max_pos)
        if CAUSAL:
            keep &= pos[None, :] <= (start + j)[:, None]
        qk = tl.where(keep, qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        v = tl.load(v_ptr + kv_off[:, None] + d[None, :], mask=s_ok[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new
    part = (pid * num_splits + split) * BLOCK_M + m_idx
    tl.store(o_ptr + part[:, None] * HEAD_DIM + d[None, :], acc)
    tl.store(m_ptr + part, m_i)
    tl.store(l_ptr + part, l_i)


@triton.jit
def _ring_attn_merge_kernel(
    o_ptr,
    m_ptr,
    l_ptr,
    out_ptr,
    num_splits,
    NUM_KV_HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    G_SUB: tl.constexpr,
    G_SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
):
    pid = tl.program_id(0)
    m = tl.program_id(1)
    kv_pid = pid // G_SPLITS
    g_split = pid % G_SPLITS
    g0 = g_split * G_SUB
    b = kv_pid // NUM_KV_HEADS
    kvh = kv_pid % NUM_KV_HEADS
    sp = tl.arange(0, MAX_SPLITS)
    sp_ok = sp < num_splits
    d = tl.arange(0, HEAD_DIM)
    part = (pid * num_splits + sp) * BLOCK_M + m
    ms = tl.load(m_ptr + part, mask=sp_ok, other=-1.0e30)
    ls = tl.load(l_ptr + part, mask=sp_ok, other=0.0)
    w = tl.exp(ms - tl.max(ms, axis=0))
    o = tl.load(
        o_ptr + part[:, None] * HEAD_DIM + d[None, :], mask=sp_ok[:, None], other=0.0
    )
    acc = tl.sum(o * w[:, None], axis=0) / tl.sum(w * ls, axis=0)
    g = m // BLOCK
    j = m % BLOCK
    out_off = (
        (b * BLOCK + j) * (NUM_KV_HEADS * GROUP) + kvh * GROUP + g0 + g
    ) * HEAD_DIM
    tl.store(out_ptr + out_off + d, acc.to(out_ptr.dtype.element_ty))


_KEYS_PER_SPLIT = 128
_BLOCK_N = 64


def _block_m(group: int, block: int) -> int:
    return max(16, triton.next_power_of_2(group * block))


def ring_attention_workspace(
    max_bs: int,
    block: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    ring_len: int,
    device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The fp32 split partials (out, max, sum) ``ring_attention`` needs for up to ``max_bs`` requests; on the meta device they only size the budget."""
    group = num_heads // num_kv_heads
    g_sub, g_splits = ring_attn_subgroups(group)
    parts = (
        max_bs
        * num_kv_heads
        * g_splits
        * triton.cdiv(ring_len, _KEYS_PER_SPLIT)
        * _block_m(g_sub, block)
    )
    f32 = dict(dtype=torch.float32, device=device)
    return (
        torch.empty(parts, head_dim, **f32),
        torch.empty(parts, **f32),
        torch.empty(parts, **f32),
    )


def ring_attention(
    q,
    ring_k,
    ring_v,
    layer: int,
    rows,
    starts,
    window: int,
    scale: float,
    workspace,
    causal: bool = False,
    *,
    max_pos: int = 0x7FFFFFFF,
) -> torch.Tensor:
    """Block attention of ``[bs*block, heads*head_dim]`` queries over a ``[layers, rows, ring_len, kv_heads, head_dim]`` KV ring.

    The ring holds position ``p`` at slot ``p % ring_len``; the block occupies ``start .. start+block-1`` and the window behind it the rest. ``causal`` hides the block's later positions from each query.
    """
    ring_len, num_kv_heads, head_dim = ring_k.shape[2:]
    bs = starts.shape[0]
    block, group = q.shape[0] // bs, q.shape[1] // (num_kv_heads * head_dim)
    g_sub, g_splits = ring_attn_subgroups(group)
    block_m, num_splits = _block_m(g_sub, block), triton.cdiv(ring_len, _KEYS_PER_SPLIT)
    split_warps = 8 if block_m >= 64 else 4
    part_o, part_m, part_l = workspace
    out = torch.empty_like(q)
    _ring_attn_split_kernel[(bs * num_kv_heads * g_splits, num_splits)](
        q,
        ring_k,
        ring_v,
        rows,
        starts,
        part_o,
        part_m,
        part_l,
        layer,
        ring_k.shape[1],
        ring_len,
        window,
        max_pos,
        scale,
        NUM_KV_HEADS=num_kv_heads,
        GROUP=group,
        G_SUB=g_sub,
        G_SPLITS=g_splits,
        BLOCK=block,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=_BLOCK_N,
        KEYS_PER_SPLIT=_KEYS_PER_SPLIT,
        CAUSAL=causal,
        num_warps=split_warps,
    )
    _ring_attn_merge_kernel[(bs * num_kv_heads * g_splits, g_sub * block)](
        part_o,
        part_m,
        part_l,
        out,
        num_splits,
        NUM_KV_HEADS=num_kv_heads,
        GROUP=group,
        G_SUB=g_sub,
        G_SPLITS=g_splits,
        BLOCK=block,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        MAX_SPLITS=triton.next_power_of_2(num_splits),
        num_warps=4,
    )
    return out


@triton.jit
def _grouped_conv_kernel(
    x_ptr,
    coef_ptr,
    base_ptr,
    out_ptr,
    hidden,
    coef_row_stride,
    block,
    TAPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0)
    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    h_ok = h < hidden
    grp = h // GROUP_SIZE
    first = n % block
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for t in tl.static_range(TAPS):
        coef = tl.load(base_ptr + t * hidden + h, mask=h_ok, other=0.0).to(tl.float32)
        coef += tl.load(
            coef_ptr + n * coef_row_stride + t * NUM_GROUPS + grp, mask=h_ok, other=0.0
        ).to(tl.float32)
        live = first >= t
        x = tl.load(x_ptr + (n - t) * hidden + h, mask=h_ok & live, other=0.0).to(
            tl.float32
        )
        acc += coef * x
    tl.store(out_ptr + n * hidden + h, acc.to(out_ptr.dtype.element_ty), mask=h_ok)


def grouped_conv(
    x: torch.Tensor, coef: torch.Tensor, base: torch.Tensor, block: int, group_size: int
) -> torch.Tensor:
    """``out[n] = sum_t (base[t] + coef[n, t, group]) * x[n - t]`` within each block of ``block`` rows; ``coef`` is ``[N, taps, groups]`` with unit inner strides."""
    n, hidden = x.shape
    taps, groups = coef.shape[1], coef.shape[2]
    assert (
        coef.stride(2) == 1
        and coef.stride(1) == groups
        and x.is_contiguous()
        and base.is_contiguous()
    )
    if not x.is_cuda:
        out = torch.zeros_like(x, dtype=torch.float32)
        xf = x.float()
        bf = base.float()
        cf = coef.float().repeat_interleave(group_size, dim=-1)  # [N, taps, H]
        row_in_block = torch.arange(n, device=x.device) % block
        for t in range(taps):
            live = (row_in_block >= t).unsqueeze(1)
            src_idx = (torch.arange(n, device=x.device) - t).clamp(min=0)
            w = bf[t].unsqueeze(0) + cf[:, t]
            out = out + torch.where(live, w * xf[src_idx], torch.zeros_like(out))
        return out.to(x.dtype)
    out = torch.empty_like(x)
    block_h = 512
    _grouped_conv_kernel[(n, triton.cdiv(hidden, block_h))](
        x,
        coef,
        base,
        out,
        hidden,
        coef.stride(0),
        block,
        TAPS=taps,
        GROUP_SIZE=group_size,
        NUM_GROUPS=groups,
        BLOCK_H=block_h,
        num_warps=4,
    )
    return out


@triton.jit
def _grouped_conv_residual_norm_kernel(
    x_ptr,
    coef_ptr,
    base_ptr,
    res_ptr,
    norm_w_ptr,
    out_ptr,
    hidden,
    coef_row_stride,
    block,
    eps,
    TAPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    WRITE_RES: tl.constexpr,
):
    """Fused DFlash2 grouped causal conv.finish + residual add + RMSNorm (magnitude c5e4bed5f).

    Covers the entire row ``[H]`` in one CTA (single pass, zero HBM round-trip for conv output).
    """
    n = tl.program_id(0)
    h = tl.arange(0, BLOCK_H)
    h_ok = h < hidden
    grp = h // GROUP_SIZE
    first = n % block
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for t in tl.static_range(TAPS):
        coef = tl.load(base_ptr + t * hidden + h, mask=h_ok, other=0.0).to(tl.float32)
        coef += tl.load(
            coef_ptr + n * coef_row_stride + t * NUM_GROUPS + grp, mask=h_ok, other=0.0
        ).to(tl.float32)
        live = first >= t
        xv = tl.load(x_ptr + (n - t) * hidden + h, mask=h_ok & live, other=0.0).to(
            tl.float32
        )
        acc += coef * xv
    # Match unfused grouped_conv dtype rounding before residual add.
    conv_val = acc.to(x_ptr.dtype.element_ty).to(tl.float32)
    res_old = tl.load(res_ptr + n * hidden + h, mask=h_ok, other=0.0).to(tl.float32)
    res_new = (res_old + conv_val).to(res_ptr.dtype.element_ty)
    if WRITE_RES:
        tl.store(res_ptr + n * hidden + h, res_new, mask=h_ok)
    res_f32 = res_new.to(tl.float32)
    rstd = tl.rsqrt(tl.sum(res_f32 * res_f32, axis=0) / hidden + eps)
    nw = tl.load(norm_w_ptr + h, mask=h_ok, other=0.0).to(tl.float32)
    normed = (res_f32 * rstd * nw).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + n * hidden + h, normed, mask=h_ok)


def grouped_conv_residual_norm(
    x: torch.Tensor,
    coef: torch.Tensor,
    base: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    block: int,
    group_size: int,
    *,
    write_residual: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``res = residual + grouped_conv(x, coef, base); out = rmsnorm(res, norm_weight, eps)``.

    Updates ``residual`` in-place when ``write_residual=True`` (matching ``RMSNormFused.forward``).
    """
    n, hidden = x.shape
    taps, groups = coef.shape[1], coef.shape[2]
    assert (
        coef.stride(2) == 1
        and coef.stride(1) == groups
        and x.is_contiguous()
        and base.is_contiguous()
        and residual.is_contiguous()
    )
    if not x.is_cuda or hidden > 8192:
        conv_out = grouped_conv(x, coef, base, block, group_size)
        res_new = (residual.float() + conv_out.float()).to(residual.dtype)
        if write_residual:
            residual.copy_(res_new)
        rf = res_new.float()
        rstd = torch.rsqrt(rf.pow(2).mean(dim=-1, keepdim=True) + eps)
        out = (rf * rstd * norm_weight.float()).to(x.dtype)
        return out, residual if write_residual else res_new

    out = torch.empty_like(x)
    block_h = triton.next_power_of_2(hidden)
    warps = 8 if block_h >= 2048 else 4
    _grouped_conv_residual_norm_kernel[(n,)](
        x,
        coef,
        base,
        residual,
        norm_weight,
        out,
        hidden,
        coef.stride(0),
        block,
        eps,
        TAPS=taps,
        GROUP_SIZE=group_size,
        NUM_GROUPS=groups,
        BLOCK_H=block_h,
        WRITE_RES=write_residual,
        num_warps=warps,
    )
    return out, residual


@triton.jit
def _norm_rope(
    x1,
    x2,
    w_ptr,
    cos,
    sin,
    eps,
    HALF: tl.constexpr,
    NORM_DTYPE: tl.constexpr = tl.float32,
):
    d = tl.arange(0, HALF)
    rstd = tl.rsqrt(
        (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / (2 * HALF) + eps
    )
    # NORM_DTYPE rounds the normed head before the rotary, as a norm that outputs that dtype would
    x1 = (x1 * rstd * tl.load(w_ptr + d).to(tl.float32)).to(NORM_DTYPE).to(tl.float32)
    x2 = (
        (x2 * rstd * tl.load(w_ptr + HALF + d).to(tl.float32))
        .to(NORM_DTYPE)
        .to(tl.float32)
    )
    return x1 * cos - x2 * sin, x2 * cos + x1 * sin


@triton.jit
def _norm_rope_store_kernel(
    src_ptr,
    src_stride,
    q_out_ptr,
    q_norm_ptr,
    k_norm_ptr,
    cos_sin_ptr,
    pos_ptr,
    rows_ptr,
    ring_k_ptr,
    ring_v_ptr,
    layer0,
    num_rows,
    ring_len,
    max_pos,
    eps,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    n = tl.program_id(0)
    per_layer = NUM_Q_HEADS + 2 * NUM_KV_HEADS
    layer_local = tl.program_id(1) // per_layer
    h = tl.program_id(1) % per_layer
    layer = layer0 + layer_local
    half: tl.constexpr = HEAD_DIM // 2
    d = tl.arange(0, half)
    base = src_ptr + n * src_stride + (layer_local * per_layer + h) * HEAD_DIM
    x1 = tl.load(base + d).to(tl.float32)
    x2 = tl.load(base + half + d).to(tl.float32)
    pos = tl.load(pos_ptr + n)
    # vllm 9141342719 guard: never index cos_sin OOB and never write a KV slot for pos >= max_pos
    # (or pos < 0), whose wrapped `pos % ring_len` would overwrite an earlier valid context position.
    pos_ok = (pos >= 0) & (pos < max_pos)
    safe_pos = tl.where(pos_ok, pos, 0)
    slot = safe_pos.to(tl.int64) % ring_len
    row = tl.load(rows_ptr + n)
    cos = tl.load(cos_sin_ptr + safe_pos * HEAD_DIM + d)
    sin = tl.load(cos_sin_ptr + safe_pos * HEAD_DIM + half + d)
    if h >= NUM_Q_HEADS + NUM_KV_HEADS:
        if pos_ok:
            dst = (
                ring_v_ptr
                + (
                    ((layer * num_rows + row) * ring_len + slot) * NUM_KV_HEADS
                    + h
                    - NUM_Q_HEADS
                    - NUM_KV_HEADS
                )
                * HEAD_DIM
            )
            tl.store(dst + d, x1.to(ring_v_ptr.dtype.element_ty))
            tl.store(dst + half + d, x2.to(ring_v_ptr.dtype.element_ty))
    elif h < NUM_Q_HEADS:
        o1, o2 = _norm_rope(x1, x2, q_norm_ptr, cos, sin, eps, half)
        dst = q_out_ptr + (n * NUM_Q_HEADS + h) * HEAD_DIM
        tl.store(dst + d, o1.to(q_out_ptr.dtype.element_ty))
        tl.store(dst + half + d, o2.to(q_out_ptr.dtype.element_ty))
    else:
        if pos_ok:
            o1, o2 = _norm_rope(
                x1, x2, k_norm_ptr + layer * HEAD_DIM, cos, sin, eps, half
            )
            dst = (
                ring_k_ptr
                + (
                    ((layer * num_rows + row) * ring_len + slot) * NUM_KV_HEADS
                    + h
                    - NUM_Q_HEADS
                )
                * HEAD_DIM
            )
            tl.store(dst + d, o1.to(ring_k_ptr.dtype.element_ty))
            tl.store(dst + half + d, o2.to(ring_k_ptr.dtype.element_ty))


def norm_rope_store(
    src: torch.Tensor,
    *,
    num_layers: int,
    num_q_heads: int,
    q_out: torch.Tensor | None,
    q_norm: torch.Tensor | None,
    k_norms: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    rows: torch.Tensor,
    ring_k: torch.Tensor,
    ring_v: torch.Tensor,
    layer0: int,
    eps: float,
    max_pos: int | None = None,
) -> None:
    """Per-head RMSNorm + NeoX RoPE of ``[n, num_layers*(q|k|v heads)*head_dim]`` rows: q into ``q_out``, k and v into the ring at ``positions % ring_len``.

    Guards KV ring writes against ``pos < 0`` or ``pos >= max_pos`` (``cos_sin.shape[0]`` by default)
    so out-of-context draft/verify positions never clobber earlier ring slots (vllm ``9141342719``).
    """
    n = src.shape[0]
    num_kv_heads, head_dim = ring_k.shape[3], ring_k.shape[4]
    eff_max_pos = int(
        cos_sin.shape[0] if max_pos is None else min(max_pos, cos_sin.shape[0])
    )
    assert (
        src.stride(1) == 1
        and cos_sin.dtype == torch.float32
        and cos_sin.shape[1] == head_dim
    )
    if not src.is_cuda:
        # Exact CPU reference path (enables CPU unit testing of max-len KV write guard).
        half = head_dim // 2
        per_layer = num_q_heads + 2 * num_kv_heads
        view = src.view(n, num_layers, per_layer, head_dim).float()
        pos_l = positions.long()
        pos_ok = (pos_l >= 0) & (pos_l < eff_max_pos)
        safe_pos = pos_l.clamp(0, max(0, eff_max_pos - 1))
        cos = cos_sin[safe_pos, :half].unsqueeze(1)  # [n, 1, half]
        sin = cos_sin[safe_pos, half:].unsqueeze(1)
        slots = safe_pos % ring_k.shape[2]
        rows_l = rows.long()
        for l_loc in range(num_layers):
            layer = layer0 + l_loc
            if num_q_heads > 0 and q_out is not None and q_norm is not None:
                q_in = view[:, l_loc, :num_q_heads, :]
                rstd = torch.rsqrt(q_in.pow(2).mean(dim=-1, keepdim=True) + eps)
                qn = q_in * rstd * q_norm.float()
                q1, q2 = qn[..., :half], qn[..., half:]
                q_rot = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
                q_out.view(n, num_q_heads, head_dim).copy_(q_rot.to(q_out.dtype))
            valid_idx = pos_ok.nonzero(as_tuple=True)[0]
            if valid_idx.numel() == 0:
                continue
            k_in = view[valid_idx, l_loc, num_q_heads : num_q_heads + num_kv_heads, :]
            v_in = view[valid_idx, l_loc, num_q_heads + num_kv_heads :, :]
            rstd_k = torch.rsqrt(k_in.pow(2).mean(dim=-1, keepdim=True) + eps)
            kn = k_in * rstd_k * k_norms[layer].float()
            k1, k2 = kn[..., :half], kn[..., half:]
            c_v, s_v = cos[valid_idx], sin[valid_idx]
            k_rot = torch.cat([k1 * c_v - k2 * s_v, k2 * c_v + k1 * s_v], dim=-1)
            ring_k[layer, rows_l[valid_idx], slots[valid_idx]] = k_rot.to(ring_k.dtype)
            ring_v[layer, rows_l[valid_idx], slots[valid_idx]] = v_in.to(ring_v.dtype)
        return

    _norm_rope_store_kernel[(n, num_layers * (num_q_heads + 2 * num_kv_heads))](
        src,
        src.stride(0),
        q_out if q_out is not None else src,
        q_norm if q_norm is not None else k_norms,
        k_norms,
        cos_sin,
        positions,
        rows,
        ring_k,
        ring_v,
        layer0,
        ring_k.shape[1],
        ring_k.shape[2],
        eff_max_pos,
        eps,
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        num_warps=1,
    )


@triton.jit
def _window_write_guarded_kernel(
    dst_ptr,  # [slots, R, H]
    rows_ptr,  # [N, H]
    pos_ptr,  # [N] int32/int64
    slots_ptr,  # [N] int64
    R,
    H,
    max_pos,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    pos = tl.load(pos_ptr + n).to(tl.int64)
    if pos < 0 or pos >= max_pos:
        return
    slot = tl.load(slots_ptr + n).to(tl.int64)
    r_idx = pos % R
    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    ok = h < H
    val = tl.load(rows_ptr + n * H + h, mask=ok, other=0)
    tl.store(dst_ptr + (slot * R + r_idx) * H + h, val, mask=ok)


def window_write_guarded(
    window_tensor: torch.Tensor,
    rows: torch.Tensor,
    positions: torch.Tensor,
    slots: torch.Tensor,
    max_pos: int,
) -> None:
    """CUDA-graph-safe guarded write into ``DFlashWindow`` skipping positions ``< 0`` or ``>= max_pos``."""
    n, H = rows.shape
    R = window_tensor.shape[1]
    if n == 0:
        return
    if not rows.is_cuda:
        pos_l = positions.long()
        ok = (pos_l >= 0) & (pos_l < max_pos)
        if ok.any():
            window_tensor[slots[ok], pos_l[ok] % R] = rows[ok]
        return
    block_h = 512
    _window_write_guarded_kernel[(n, triton.cdiv(H, block_h))](
        window_tensor,
        rows.contiguous(),
        positions,
        slots,
        R,
        H,
        max_pos,
        BLOCK_H=block_h,
        num_warps=4,
    )


@triton.jit
def _selector_kernel(
    ids_ptr,
    unary_ptr,
    state_ptr,
    anchor_ptr,
    pre_ptr,
    suc_ptr,
    temp_ptr,
    greedy_ptr,
    u_ptr,
    tok_ptr,
    q_ptr,
    SLOTS: tl.constexpr,
    TOP_K: tl.constexpr,
    RANK: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.arange(0, TOP_K)
    r = tl.arange(0, RANK)
    temperature = tl.load(temp_ptr + b)
    greedy = tl.load(greedy_ptr + b) != 0
    prev = tl.load(anchor_ptr + b)
    for slot in tl.static_range(SLOTS):
        base = (b * SLOTS + slot) * TOP_K
        cand = tl.load(ids_ptr + base + c)
        w = tl.load(pre_ptr + prev * RANK + r).to(tl.float32) * tl.load(
            state_ptr + (b * SLOTS + slot) * RANK + r
        ).to(tl.float32)
        keys = tl.load(suc_ptr + cand[:, None] * RANK + r[None, :]).to(tl.float32)
        scores = tl.load(unary_ptr + base + c) + tl.sum(keys * w[None, :], axis=1)
        if greedy:
            best = tl.max(scores, axis=0)
            index = tl.min(tl.where(scores == best, c, TOP_K), axis=0)
            probs = tl.where(c == index, 1.0, 0.0)
        else:
            scaled = scores / temperature
            e = tl.exp(scaled - tl.max(scaled, axis=0))
            probs = e / tl.sum(e, axis=0)
            u = tl.load(u_ptr + b * SLOTS + slot)
            index = tl.minimum(
                tl.sum(tl.where(u >= tl.cumsum(probs, axis=0), 1, 0), axis=0), TOP_K - 1
            )
            # fp32 cdf rounding can land u on a candidate whose q underflowed to 0, which rejection would accept on any p > 0
            index = tl.max(tl.where((c <= index) & (probs > 0), c, 0), axis=0)
        tl.store(q_ptr + base + c, probs)
        prev = tl.sum(tl.where(c == index, cand, 0), axis=0)
        tl.store(tok_ptr + b * SLOTS + slot, prev)


def selector_walk(ids, unary, state, anchor, pre, suc, temperature, greedy, uniforms):
    """One path through the candidate lattice per request: slot e scores ``unary[e] + <pre[prev] * state[e], suc[cand]>`` for the chosen predecessor only.

    Argmax on ``greedy`` rows, else drawn from softmax(scores / temperature) with ``uniforms``; returns tokens ``[bs, slots]`` and q ``[bs, slots, top_k]``.
    """
    bs, slots, top_k = ids.shape
    tokens = torch.empty(bs, slots, dtype=torch.int64, device=ids.device)
    q = torch.empty(bs, slots, top_k, dtype=torch.float32, device=ids.device)
    _selector_kernel[(bs,)](
        ids,
        unary,
        state,
        anchor,
        pre,
        suc,
        temperature,
        greedy,
        uniforms,
        tokens,
        q,
        SLOTS=slots,
        TOP_K=top_k,
        RANK=pre.shape[1],
        num_warps=4,
    )
    return tokens, q


@triton.jit
def _selector_gumbel_kernel(
    ids_ptr,
    unary_ptr,
    state_ptr,
    anchor_ptr,
    pre_ptr,
    suc_ptr,
    temp_ptr,
    greedy_ptr,
    u_ptr,
    starts_ptr,
    gumbel_seeds_ptr,
    gumbel_mask_ptr,
    tok_ptr,
    q_ptr,
    SLOTS: tl.constexpr,
    TOP_K: tl.constexpr,
    RANK: tl.constexpr,
):
    """1-launch CUDA-graph-safe DFlash2 lattice walk with coupled Philox4x32 Gumbel-Max."""
    b = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, TOP_K)
    r = tl.arange(0, RANK)
    temperature = tl.maximum(tl.load(temp_ptr + b).to(tl.float32), 1e-6)
    greedy = tl.load(greedy_ptr + b) != 0
    use_gumbel = (tl.load(gumbel_mask_ptr + b) != 0) & (~greedy)
    seed = tl.load(gumbel_seeds_ptr + b).to(tl.int64)
    k0 = (seed & 0xFFFFFFFF).to(tl.uint32)
    k1 = ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32)
    start_pos = tl.load(starts_ptr + b).to(tl.int64)
    prev = tl.load(anchor_ptr + b).to(tl.int64)
    sentinel_id = tl.full((), 9223372036854775807, dtype=tl.int64)
    neg_inf = tl.full((), float("-inf"), dtype=tl.float32)
    eps_p = tl.full((), 1e-38, dtype=tl.float32)

    for slot in tl.static_range(SLOTS):
        base = (b * SLOTS + slot) * TOP_K
        cand = tl.load(ids_ptr + base + c).to(tl.int64)
        w = tl.load(pre_ptr + prev * RANK + r).to(tl.float32) * tl.load(
            state_ptr + (b * SLOTS + slot) * RANK + r
        ).to(tl.float32)
        keys = tl.load(suc_ptr + cand[:, None] * RANK + r[None, :]).to(tl.float32)
        scores = tl.load(unary_ptr + base + c).to(tl.float32) + tl.sum(
            keys * w[None, :], axis=1
        )

        # Greedy path (lowest candidate index on tie, matching _selector_kernel).
        best_s = tl.max(scores, axis=0)
        g_idx = tl.min(tl.where(scores == best_s, c, TOP_K), axis=0)
        greedy_probs = tl.where(c == g_idx, 1.0, 0.0).to(tl.float32)
        greedy_tok = tl.sum(tl.where(c == g_idx, cand, 0), axis=0).to(tl.int64)

        # Softmax distribution for non-greedy rows.
        scaled = scores / temperature
        e = tl.exp(scaled - tl.max(scaled, axis=0))
        soft_probs = (e / tl.sum(e, axis=0)).to(tl.float32)

        # Seeded / standard inverse-CDF path.
        u = tl.load(u_ptr + b * SLOTS + slot).to(tl.float32)
        cdf_idx = tl.minimum(
            tl.sum(tl.where(u >= tl.cumsum(soft_probs, axis=0), 1, 0), axis=0),
            TOP_K - 1,
        )
        cdf_idx = tl.max(tl.where((c <= cdf_idx) & (soft_probs > 0.0), c, 0), axis=0)
        cdf_tok = tl.sum(tl.where(c == cdf_idx, cand, 0), axis=0).to(tl.int64)

        # Coupled Philox4x32 Gumbel-Max path (lowest token-id tie-break).
        pos = start_pos + slot
        p_lo = (pos & 0xFFFFFFFF).to(tl.uint32)
        p_hi = ((pos >> 32) & 0xFFFFFFFF).to(tl.uint32)
        g = _philox_gumbel_u32((cand & 0xFFFFFFFF).to(tl.uint32), p_lo, p_hi, k0, k1)
        g_scores = tl.where(
            soft_probs > 0.0,
            tl.log(tl.maximum(soft_probs, eps_p)) + g,
            neg_inf,
        ).to(tl.float32)
        max_gs = tl.max(g_scores, axis=0).to(tl.float32)
        gumbel_tok = tl.min(tl.where(g_scores == max_gs, cand, sentinel_id), axis=0).to(
            tl.int64
        )

        probs = tl.where(greedy, greedy_probs, soft_probs)
        prev = tl.where(greedy, greedy_tok, tl.where(use_gumbel, gumbel_tok, cdf_tok))
        tl.store(q_ptr + base + c, probs)
        tl.store(tok_ptr + b * SLOTS + slot, prev)


def selector_walk_gumbel(
    ids: torch.Tensor,
    unary: torch.Tensor,
    state: torch.Tensor,
    anchor: torch.Tensor,
    pre: torch.Tensor,
    suc: torch.Tensor,
    temperature: torch.Tensor,
    greedy: torch.Tensor,
    uniforms: torch.Tensor,
    starts: torch.Tensor,
    gumbel_seeds: torch.Tensor,
    gumbel_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """1-launch Triton DFlash2 candidate lattice walk with coupled Philox4x32 Gumbel-Max."""
    bs, slots, top_k = ids.shape
    dev = ids.device
    tokens = torch.empty(bs, slots, dtype=torch.int64, device=dev)
    q = torch.empty(bs, slots, top_k, dtype=torch.float32, device=dev)
    _selector_gumbel_kernel[(bs,)](
        ids.contiguous(),
        unary.contiguous(),
        state.contiguous(),
        anchor.to(device=dev, dtype=torch.int64).contiguous(),
        pre,
        suc,
        temperature.float().contiguous(),
        greedy.contiguous(),
        uniforms.float().contiguous(),
        starts.to(device=dev, dtype=torch.int64).contiguous(),
        gumbel_seeds.to(device=dev, dtype=torch.int64).contiguous(),
        gumbel_mask.contiguous(),
        tokens,
        q,
        SLOTS=slots,
        TOP_K=top_k,
        RANK=pre.shape[1],
        num_warps=4,
    )
    return tokens, q


# ---------------------------------------------------------------------- 1-launch committed block kernels (sglang 1b38828fea)


@triton.jit
def _dflash_accept_and_pack_kernel(
    target_ptr,  # [bs, width] int64
    drafts_ptr,  # [bs, k] int64
    packed_ptr,  # [bs, width + 1] int64
    target_row_stride,
    drafts_row_stride,
    packed_row_stride,
    k,
    width,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    in_w = cols < width
    t_val = tl.load(target_ptr + row * target_row_stride + cols, mask=in_w, other=0).to(
        tl.int64
    )
    tl.store(packed_ptr + row * packed_row_stride + cols, t_val, mask=in_w)
    in_k = cols < k
    d_val = tl.load(drafts_ptr + row * drafts_row_stride + cols, mask=in_k, other=0).to(
        tl.int64
    )
    # First mismatch column in [0, k); if all match, min returns k.
    mismatch = tl.where(in_k & (d_val != t_val), cols, k)
    emitted = tl.min(mismatch, axis=0).to(tl.int64)
    tl.store(packed_ptr + row * packed_row_stride + width, emitted)


@triton.jit
def _dflash_commit_block_kernel(
    drafts_ptr,  # [bs, k] int64
    emitted_ptr,  # [bs] int64
    bonus_ptr,  # [bs] int64
    packed_ptr,  # [bs, width + 1] int64
    drafts_row_stride,
    packed_row_stride,
    k,
    width,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    emitted = tl.load(emitted_ptr + row).to(tl.int64)
    bonus = tl.load(bonus_ptr + row).to(tl.int64)
    d_val = tl.load(
        drafts_ptr + row * drafts_row_stride + cols, mask=cols < k, other=0
    ).to(tl.int64)
    out_val = tl.where(cols == emitted, bonus, d_val)
    tl.store(packed_ptr + row * packed_row_stride + cols, out_val, mask=cols < width)
    tl.store(packed_ptr + row * packed_row_stride + width, emitted)


@triton.jit
def _dflash_chain_accept_indices_kernel(
    emitted_ptr,  # [bs] int64 (0..k accepted drafts; commits emitted + 1 tokens)
    out_ptr,  # [bs, block_size] int64
    block_size,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    commit_len = tl.load(emitted_ptr + row).to(tl.int64) + 1
    flat = row * block_size + cols.to(tl.int64)
    val = tl.where(cols < commit_len, flat, -1)
    tl.store(out_ptr + row * block_size + cols, val, mask=cols < block_size)


def dflash_accept_and_pack(
    target: torch.Tensor, drafts: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(out [bs, width], emitted [bs], packed [bs, width + 1])`` in 1 kernel launch."""
    bs, k = drafts.shape
    width = k + 1
    target_2d = target.view(bs, width).to(torch.int64).contiguous()
    if not target_2d.is_cuda or bs == 0:
        emitted = (drafts == target_2d[:, :k]).to(torch.int64).cumprod(dim=1).sum(dim=1)
        packed = torch.cat([target_2d, emitted.unsqueeze(1)], dim=1)
        return packed[:, :width], packed[:, width], packed
    drafts_2d = drafts.to(torch.int64).contiguous()
    packed = torch.empty((bs, width + 1), dtype=torch.int64, device=target_2d.device)
    _dflash_accept_and_pack_kernel[(bs,)](
        target_2d,
        drafts_2d,
        packed,
        target_2d.stride(0),
        drafts_2d.stride(0),
        packed.stride(0),
        k,
        width,
        BLOCK=max(16, triton.next_power_of_2(width)),
        num_warps=1,
    )
    return packed[:, :width], packed[:, width], packed


def dflash_commit_block(
    drafts: torch.Tensor,
    emitted: torch.Tensor,
    bonus_tokens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build committed block ``(out [bs, width], packed [bs, width + 1])`` in 1 kernel launch (sglang ``1b38828fea``)."""
    bs, k = drafts.shape
    width = k + 1
    em_i64 = emitted.to(torch.int64).contiguous()
    bonus_i64 = bonus_tokens.to(torch.int64).contiguous()
    if not drafts.is_cuda or bs == 0:
        out = torch.empty((bs, width), dtype=torch.int64, device=drafts.device)
        if k > 0:
            out[:, :k] = drafts.to(torch.int64)
            out[:, k] = 0
        else:
            out.zero_()
        out.scatter_(1, em_i64.view(-1, 1), bonus_i64.view(-1, 1))
        packed = torch.cat([out, em_i64.unsqueeze(1)], dim=1)
        return packed[:, :width], packed
    drafts_i64 = drafts.to(torch.int64).contiguous()
    packed = torch.empty((bs, width + 1), dtype=torch.int64, device=drafts.device)
    _dflash_commit_block_kernel[(bs,)](
        drafts_i64,
        em_i64,
        bonus_i64,
        packed,
        drafts_i64.stride(0),
        packed.stride(0),
        k,
        width,
        BLOCK=max(16, triton.next_power_of_2(width)),
        num_warps=1,
    )
    return packed[:, :width], packed


def dflash_chain_accept_indices(emitted: torch.Tensor, block_size: int) -> torch.Tensor:
    """Build ``[bs, block_size]`` flat committed indices (``row * block_size + j`` if ``j <= emitted[row]`` else ``-1``) in 1 launch."""
    bs = emitted.shape[0]
    em_i64 = emitted.to(torch.int64).contiguous()
    if not em_i64.is_cuda or bs == 0:
        cols = torch.arange(block_size, dtype=torch.int64, device=em_i64.device)
        rows = torch.arange(bs, dtype=torch.int64, device=em_i64.device)
        flat = rows[:, None] * block_size + cols[None, :]
        return torch.where(cols[None, :] <= em_i64[:, None], flat, -1)
    out = torch.empty((bs, block_size), dtype=torch.int64, device=em_i64.device)
    _dflash_chain_accept_indices_kernel[(bs,)](
        em_i64,
        out,
        block_size,
        BLOCK=max(16, triton.next_power_of_2(block_size)),
        num_warps=1,
    )
    return out
