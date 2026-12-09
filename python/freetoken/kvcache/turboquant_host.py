# SPDX-License-Identifier: Apache-2.0
# Adapted from TensorRT-LLM (tensorrt_llm/_torch/kv_cache_compression/quantization_for_cold_page/
# turboquant_{math,kernels,quantization}.py, commit 67576aaf4a)
"""Opt-in TurboQuant (3.5-bit default) cold-page host KV compression for QSA pools.

Data-oblivious, zero-calibration orthogonal rotation + symmetric Lloyd-Max scalar quantization
(Zandieh et al., arXiv 2504.19874, Algorithm 1 MSE). Compresses ONLY cold K/V planes residing in
the pinned host arena (~2.2x-2.4x capacity vs FP8 KV and ~4.2x vs BF16 KV, cutting PCIe D2H/H2D
bytes proportionally) while keeping hot GPU VRAM KV in its runtime format (FP8/BF16/INT8) and
preserving QSA compressed index slabs, MRoPE positions, and GDN recurrent states 100% losslessly.

Strictly sm_89 compatible (pure Triton + CPU fallback sharing one exact binary page layout).
"""

from __future__ import annotations

import ctypes
import functools
import math
import mmap
import os
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from freetoken.kernel.triton.e4m3_compat import (
    e4m3_f32_to_u8,
    e4m3_native_cx,
    e4m3_u8_to_f32,
    f32_to_e4m3,
    round_e4m3,
)
from freetoken.kvcache.format import KVFormat

ROTATION = 0
REGULAR_ROTATION = 1

_MAX_SUPPORT = 12.0
_GRID_POINTS = 1 << 18
_MAX_ITERATIONS = 2000
_ALIGNMENT = 16
_BLK = 4096
_PIN_GROUP_BYTES = 4 << 30
_BIT_PLANES = {1: (1, 0), 2: (2, 0), 3: (2, 1), 4: (4, 0)}
_SUPPORTED_BITS = (2.0, 2.5, 3.0, 3.5, 4.0)
_SUPPORTED_KV_FORMATS = frozenset({"none", "fp8_per_token_head", "int8_per_token_head"})
_LUT_STRIDE = 16
_DEFAULT_SEED = 20261209


def _align_up(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


def _generator(seed: int, dim: int, purpose: int) -> torch.Generator:
    mixed = (
        seed * 0x9E3779B97F4A7C15
        + dim * 0xBF58476D1CE4E5B9
        + purpose * 0x94D049BB133111EB
    ) % (1 << 63)
    return torch.Generator(device="cpu").manual_seed(mixed)


@functools.cache
def haar_rotation(seed: int, dim: int, purpose: int = ROTATION) -> torch.Tensor:
    """Return a deterministic Haar-distributed orthogonal ``[dim, dim]`` float64 matrix."""
    gaussian = torch.randn(
        dim, dim, generator=_generator(seed, dim, purpose), dtype=torch.float64
    )
    q, r = torch.linalg.qr(gaussian)
    return q * torch.sign(torch.diagonal(r)).unsqueeze(0)


@functools.cache
def lloyd_max_codebook(dim: int, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(centroids, thresholds)`` of the optimal symmetric ``bits``-bit scalar quantizer
    for a rotated coordinate in ``sqrt(dim)``-scaled units."""
    if dim < 4 or not 1 <= bits <= 8:
        raise ValueError(f"unsupported TurboQuant codebook: dim={dim}, bits={bits}")
    support = min(math.sqrt(dim), _MAX_SUPPORT)
    edges = torch.linspace(-support, support, _GRID_POINTS + 1, dtype=torch.float64)
    grid = 0.5 * (edges[1:] + edges[:-1])
    log_density = 0.5 * (dim - 3) * torch.log1p(-(grid * grid) / dim)
    density = torch.exp(log_density - log_density.max())
    cumulative_mass = torch.cat(
        [torch.zeros(1, dtype=torch.float64), torch.cumsum(density, 0)]
    )
    cumulative_moment = torch.cat(
        [torch.zeros(1, dtype=torch.float64), torch.cumsum(density * grid, 0)]
    )
    levels = 1 << bits
    probabilities = (torch.arange(levels, dtype=torch.float64) + 0.5) / levels
    centroids = math.sqrt(2.0) * torch.erfinv(2.0 * probabilities - 1.0)
    for _ in range(_MAX_ITERATIONS):
        thresholds = 0.5 * (centroids[1:] + centroids[:-1])
        cuts = torch.searchsorted(grid, thresholds)
        bounds = torch.cat(
            [torch.zeros(1, dtype=torch.long), cuts, torch.tensor([grid.numel()])]
        )
        mass = cumulative_mass[bounds[1:]] - cumulative_mass[bounds[:-1]]
        moment = cumulative_moment[bounds[1:]] - cumulative_moment[bounds[:-1]]
        updated = moment / mass
        if torch.max(torch.abs(updated - centroids)) < 1e-12:
            centroids = updated
            break
        centroids = updated
    centroids = 0.5 * (centroids - centroids.flip(0))
    return centroids, 0.5 * (centroids[1:] + centroids[:-1])


@functools.cache
def codebook_distortion(dim: int, bits: int) -> float:
    """Expected ``||x - x_hat||^2 / ||x||^2`` of the Lloyd-Max codebook (Theorem 1)."""
    centroids, thresholds = lloyd_max_codebook(dim, bits)
    support = min(math.sqrt(dim), _MAX_SUPPORT)
    edges = torch.linspace(-support, support, _GRID_POINTS + 1, dtype=torch.float64)
    grid = 0.5 * (edges[1:] + edges[:-1])
    density = torch.exp(0.5 * (dim - 3) * torch.log1p(-(grid * grid) / dim))
    density = density / density.sum()
    quantized = centroids[torch.searchsorted(thresholds, grid)]
    return float((density * (grid - quantized) ** 2).sum())


def turboquant_supported(
    kv_format: KVFormat,
    head_dim: int,
    page_size: int,
    bits: float = 3.5,
) -> bool:
    """True when TurboQuant cold-page compression supports this QSA pool geometry."""
    if kv_format.name not in _SUPPORTED_KV_FORMATS:
        return False
    if float(bits) not in _SUPPORTED_BITS:
        return False
    if head_dim < 64 or (head_dim & (head_dim - 1)) != 0 or head_dim > 512:
        return False
    if page_size <= 0 or (page_size & (page_size - 1)) != 0:
        return False
    return True


@dataclass(frozen=True)
class TurboQuantLayout:
    """Binary byte layout of one compressed KV plane of one QSA page (16-byte aligned)."""

    head_dim: int
    page_size: int
    num_kv_heads: int
    bits: float

    @property
    def fractional(self) -> bool:
        return self.bits != int(self.bits)

    @property
    def rows(self) -> int:
        return self.num_kv_heads * self.page_size

    @property
    def group_bits(self) -> tuple[int, ...]:
        if self.fractional:
            return (math.ceil(self.bits), math.floor(self.bits))
        return (int(self.bits),)

    @property
    def group_dims(self) -> tuple[int, ...]:
        if self.fractional:
            hi = self.head_dim // 4
            return (hi, self.head_dim - hi)
        return (self.head_dim,)

    @property
    def chunk_size(self) -> int:
        if self.fractional:
            return min(self.head_dim // 4, 32)
        return min(self.head_dim, 32)

    @property
    def bit_planes(self) -> tuple[tuple[int, int], ...]:
        return tuple(_BIT_PLANES[b] for b in self.group_bits)

    def regions(self) -> dict[str, int]:
        """Byte offsets of every region inside one compressed plane, plus total ``end``."""
        offsets: dict[str, int] = {}
        cursor = 0
        group_names = "AB" if self.fractional else "A"
        for g_name, g_dim, (w0, w1) in zip(
            group_names, self.group_dims, self.bit_planes, strict=True
        ):
            offsets[f"{g_name}0"] = cursor
            cursor += _align_up(self.rows * g_dim * w0 // 8, _ALIGNMENT)
            offsets[f"{g_name}1"] = cursor
            if w1 > 0:
                cursor += _align_up(self.rows * g_dim * w1 // 8, _ALIGNMENT)
        offsets["scale"] = cursor
        cursor += _align_up(self.rows * 2 * len(self.group_dims), _ALIGNMENT)
        if self.fractional:
            offsets["mask"] = cursor
            cursor += _align_up(self.num_kv_heads * (self.head_dim // 8), _ALIGNMENT)
        offsets["end"] = _align_up(cursor, _ALIGNMENT)
        return offsets

    @property
    def plane_bytes(self) -> int:
        return self.regions()["end"]


def _codebook_constants(dim: int, bits: int) -> tuple[float, ...]:
    """Positive half of the symmetric codebook as ``(T1..T7, C0..C7)`` for Triton."""
    centroids, thresholds = lloyd_max_codebook(dim, bits)
    half = 1 << (bits - 1)
    pos_t = [float(t) for t in thresholds[half:]]
    pos_c = [float(c) for c in centroids[half:]]
    return tuple(pos_t + [0.0] * (7 - len(pos_t)) + pos_c + [0.0] * (8 - len(pos_c)))


def _build_lut(layout: TurboQuantLayout, device: torch.device) -> torch.Tensor:
    table = torch.zeros(2, _LUT_STRIDE, dtype=torch.float32)
    dims = layout.group_dims
    bits = layout.group_bits
    entries = (
        ((dims[0], bits[0]), (dims[1], bits[1]))
        if layout.fractional
        else ((dims[0], bits[0]), (dims[0], bits[0]))
    )
    for row, (d, b) in enumerate(entries):
        centroids, _ = lloyd_max_codebook(d, b)
        table[row, : 1 << b] = centroids.to(torch.float32)
    return table.to(device)


def _build_rotations(
    layout: TurboQuantLayout, seed: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(w_enc [D, D], w_dec [D, D])`` fp16 block-diagonal orthogonal rotation matrices."""
    d = layout.head_dim
    w = torch.zeros(d, d, dtype=torch.float64)
    if layout.fractional:
        d_hi, d_lo = layout.group_dims
        w[:d_hi, :d_hi] = haar_rotation(seed, d_hi, ROTATION)
        w[d_hi:, d_hi:] = haar_rotation(seed, d_lo, REGULAR_ROTATION)
    else:
        w[:, :] = haar_rotation(seed, d, ROTATION)
    w_enc = w.to(torch.float16).contiguous().to(device)
    w_dec = w.T.to(torch.float16).contiguous().to(device)
    return w_enc, w_dec


# ---------------------------------------------------------------------------
# Pure-Triton sm_89 encode & decode kernels (zero Hopper/Blackwell-only ops)
# ---------------------------------------------------------------------------


@triton.jit
def _tq_pack(codes, W: tl.constexpr, BLOCK_M: tl.constexpr, C: tl.constexpr):
    K: tl.constexpr = 8 // W
    grouped = tl.reshape(codes, (BLOCK_M, C // K, K))
    shifts = tl.arange(0, K) * W
    return tl.sum(grouped << shifts[None, None, :], axis=2).to(tl.uint8)


@triton.jit
def _tq_unpack(packed, W: tl.constexpr, BLOCK_M: tl.constexpr, C: tl.constexpr):
    K: tl.constexpr = 8 // W
    shifts = tl.arange(0, K) * W
    fields = (packed.to(tl.int32)[:, :, None] >> shifts[None, None, :]) & ((1 << W) - 1)
    return tl.reshape(fields, (BLOCK_M, C))


@triton.jit
def _tq_quantize(v, BITS: tl.constexpr, CB):
    H: tl.constexpr = 1 << (BITS - 1)
    T1, T2, T3, T4, T5, T6, T7 = CB[0], CB[1], CB[2], CB[3], CB[4], CB[5], CB[6]
    C0, C1, C2, C3, C4, C5, C6, C7 = (
        CB[7],
        CB[8],
        CB[9],
        CB[10],
        CB[11],
        CB[12],
        CB[13],
        CB[14],
    )
    a = tl.abs(v)
    if BITS == 1:
        m = tl.zeros(a.shape, tl.int32)
        mag = tl.zeros(a.shape, tl.float32) + C0
    elif BITS == 2:
        b0 = a > T1
        m = b0.to(tl.int32)
        mag = tl.where(b0, C1, C0)
    elif BITS == 3:
        b1 = a > T2
        b0 = a > tl.where(b1, T3, T1)
        m = 2 * b1.to(tl.int32) + b0.to(tl.int32)
        mag = tl.where(b1, tl.where(b0, C3, C2), tl.where(b0, C1, C0))
    else:
        b2 = a > T4
        b1 = a > tl.where(b2, T6, T2)
        b0 = a > tl.where(b2, tl.where(b1, T7, T5), tl.where(b1, T3, T1))
        m = 4 * b2.to(tl.int32) + 2 * b1.to(tl.int32) + b0.to(tl.int32)
        mag = tl.where(
            b2,
            tl.where(b1, tl.where(b0, C7, C6), tl.where(b0, C5, C4)),
            tl.where(b1, tl.where(b0, C3, C2), tl.where(b0, C1, C0)),
        )
    positive = v > 0
    return tl.where(positive, H + m, H - 1 - m), tl.where(positive, mag, -mag)


@triton.jit
def _tq_prescale(amax):
    exponent = (amax.to(tl.int32, bitcast=True) >> 23) & 0xFF
    return (tl.maximum(254 - exponent, 1) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _tq_load_hot_channels(
    row_kv_ptr, row_scale, row_mask, channels, KV_FMT: tl.constexpr
):
    if KV_FMT == "none":
        raw = tl.load(
            row_kv_ptr[:, None] + channels[None, :], mask=row_mask[:, None], other=0.0
        )
        return raw.to(tl.float32)
    raw = tl.load(
        row_kv_ptr[:, None] + channels[None, :], mask=row_mask[:, None], other=0
    )
    if KV_FMT == "fp8_per_token_head":
        if e4m3_native_cx():
            val = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        else:
            val = e4m3_u8_to_f32(raw)
        return val * row_scale[:, None]
    else:
        return raw.to(tl.float32) * row_scale[:, None]


@triton.jit
def _tq_store_hot_channels(
    row_kv_ptr,
    row_mask,
    vals,
    inv_scale,
    channels,
    KV_FMT: tl.constexpr,
    HOT_ELEM: tl.constexpr,
):
    if KV_FMT == "none":
        if HOT_ELEM == tl.float16:
            vals = tl.minimum(tl.maximum(vals, -65504.0), 65504.0)
        tl.store(
            row_kv_ptr[:, None] + channels[None, :],
            vals.to(HOT_ELEM),
            mask=row_mask[:, None],
        )
    elif KV_FMT == "fp8_per_token_head":
        q = tl.clamp(vals * inv_scale[:, None], -448.0, 448.0)
        if e4m3_native_cx():
            codes = f32_to_e4m3(q).to(tl.uint8, bitcast=True)
        else:
            codes = e4m3_f32_to_u8(round_e4m3(q))
        tl.store(
            row_kv_ptr[:, None] + channels[None, :],
            codes,
            mask=row_mask[:, None],
        )
    else:
        q = vals * inv_scale[:, None]
        codes = tl.clamp(tl.where(q >= 0, q + 0.5, q - 0.5), -128.0, 127.0).to(tl.int8)
        tl.store(
            row_kv_ptr[:, None] + channels[None, :],
            codes,
            mask=row_mask[:, None],
        )


@triton.jit
def _tq_store_codes(
    cold_base,
    code,
    chunk_j,
    cold_rows,
    row_mask,
    OFF0: tl.constexpr,
    W0: tl.constexpr,
    OFF1: tl.constexpr,
    W1: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    C: tl.constexpr,
):
    CB0: tl.constexpr = C * W0 // 8
    plane0 = code & ((1 << W0) - 1)
    offs0 = (
        chunk_j * (ROWS * CB0) + cold_rows[:, None] * CB0 + tl.arange(0, CB0)[None, :]
    )
    tl.store(
        cold_base + OFF0 + offs0,
        _tq_pack(plane0, W0, BLOCK_M, C),
        mask=row_mask[:, None],
    )
    if W1 > 0:
        CB1: tl.constexpr = C * W1 // 8
        offs1 = (
            chunk_j * (ROWS * CB1)
            + cold_rows[:, None] * CB1
            + tl.arange(0, CB1)[None, :]
        )
        tl.store(
            cold_base + OFF1 + offs1,
            _tq_pack(code >> W0, W1, BLOCK_M, C),
            mask=row_mask[:, None],
        )


@triton.jit
def _tq_load_codes(
    cold_base,
    chunk_j,
    cold_rows,
    row_mask,
    OFF0: tl.constexpr,
    W0: tl.constexpr,
    OFF1: tl.constexpr,
    W1: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    C: tl.constexpr,
):
    CB0: tl.constexpr = C * W0 // 8
    offs0 = (
        chunk_j * (ROWS * CB0) + cold_rows[:, None] * CB0 + tl.arange(0, CB0)[None, :]
    )
    low = tl.load(cold_base + OFF0 + offs0, mask=row_mask[:, None], other=0)
    code = _tq_unpack(low, W0, BLOCK_M, C)
    if W1 > 0:
        CB1: tl.constexpr = C * W1 // 8
        offs1 = (
            chunk_j * (ROWS * CB1)
            + cold_rows[:, None] * CB1
            + tl.arange(0, CB1)[None, :]
        )
        high = tl.load(cold_base + OFF1 + offs1, mask=row_mask[:, None], other=0)
        code |= _tq_unpack(high, W1, BLOCK_M, C) << W0
    return code


@triton.jit
def _tq_sort_mask_channels(mask_ptr, D: tl.constexpr):
    """Unpack ``D // 8`` mask bytes into ``[D]`` int32 channel indices (high group then low group)."""
    word_idx = tl.arange(0, D // 16)
    words = tl.load(mask_ptr.to(tl.pointer_type(tl.uint16)) + word_idx)
    bits = (words.to(tl.uint32)[:, None] >> tl.arange(0, 16)[None, :]) & 1
    is_high = tl.reshape(bits, (D,)).to(tl.int32)
    channel = tl.arange(0, D)
    group = 1 - is_high
    return tl.sort((group << 10) | channel) & 0x3FF


@triton.jit
def _tq_encode_fractional_kernel(
    src_pages_ptr,
    dst_pages_ptr,
    hot_kv_ptrs,
    hot_sc_ptrs,
    cold_kv_ptrs,
    w_enc_ptr,
    split_mask_ptr,
    num_kv_heads,
    D: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    ROWS: tl.constexpr,
    SUB_ROWS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    C: tl.constexpr,
    COLD_PLANE_BYTES: tl.constexpr,
    BITS0: tl.constexpr,
    CB0: tl.constexpr,
    BITS1: tl.constexpr,
    CB1: tl.constexpr,
    OFF_A0: tl.constexpr,
    W_A0: tl.constexpr,
    OFF_A1: tl.constexpr,
    W_A1: tl.constexpr,
    OFF_B0: tl.constexpr,
    W_B0: tl.constexpr,
    OFF_B1: tl.constexpr,
    W_B1: tl.constexpr,
    OFF_SCALE: tl.constexpr,
    OFF_MASK: tl.constexpr,
    KV_FMT: tl.constexpr,
    HOT_ELEM: tl.constexpr,
) -> None:
    """Encode one KV head of one plane of one QSA page into fractional TurboQuant (3.5/2.5-bit)."""
    G_HI: tl.constexpr = D // 4
    G_LO: tl.constexpr = 3 * D // 4
    R0: tl.constexpr = D // 2
    R1: tl.constexpr = D // 4

    p_idx = tl.program_id(0)
    plane = tl.program_id(1)
    head = tl.program_id(2)

    src_page = tl.load(src_pages_ptr + p_idx).to(tl.int64)
    dst_page = tl.load(dst_pages_ptr + p_idx).to(tl.int64)

    hot_kv_base = tl.load(hot_kv_ptrs + plane).to(tl.pointer_type(HOT_ELEM))
    hot_sc_base = tl.load(hot_sc_ptrs + plane).to(tl.pointer_type(tl.float32))
    cold_base = (
        tl.load(cold_kv_ptrs + plane).to(tl.pointer_type(tl.uint8))
        + dst_page * COLD_PLANE_BYTES
    )

    # Copy this (plane, head) mask into the cold page so decoding is self-contained.
    split_idx = (plane * num_kv_heads + head).to(tl.int64)
    src_mask = split_mask_ptr + split_idx * (D // 8)
    dst_mask = cold_base + OFF_MASK + head * (D // 8)
    word_idx = tl.arange(0, D // 16)
    words = tl.load(src_mask.to(tl.pointer_type(tl.uint16)) + word_idx)
    tl.store(dst_mask.to(tl.pointer_type(tl.uint16)) + word_idx, words)
    sorted_ch = _tq_sort_mask_channels(src_mask, D)
    c_hi = tl.gather(sorted_ch, tl.arange(0, G_HI), axis=0)
    c_lo0 = tl.gather(sorted_ch, G_HI + tl.arange(0, R0), axis=0)
    c_lo1 = tl.gather(sorted_ch, G_HI + R0 + tl.arange(0, R1), axis=0)

    lane = tl.arange(0, BLOCK_M)
    row_mask = lane < SUB_ROWS
    scale_ptr = (cold_base + OFF_SCALE).to(tl.pointer_type(tl.bfloat16))
    r_hi_offs = tl.arange(0, G_HI)
    r_lo0_offs = G_HI + tl.arange(0, R0)
    r_lo1_offs = G_HI + R0 + tl.arange(0, R1)

    for part in range(PAGE_SIZE // SUB_ROWS):
        tok = part * SUB_ROWS + lane
        cold_rows = head * PAGE_SIZE + tok
        slot = src_page * PAGE_SIZE + tok
        row_kv_ptr = hot_kv_base + (slot * num_kv_heads + head) * D
        if KV_FMT == "none":
            row_scale = tl.full((BLOCK_M,), 1.0, dtype=tl.float32)
        else:
            row_scale = tl.load(
                hot_sc_base + slot * num_kv_heads + head, mask=row_mask, other=0.0
            )
        x_hi = _tq_load_hot_channels(row_kv_ptr, row_scale, row_mask, c_hi, KV_FMT)
        x_lo0 = _tq_load_hot_channels(row_kv_ptr, row_scale, row_mask, c_lo0, KV_FMT)
        x_lo1 = _tq_load_hot_channels(row_kv_ptr, row_scale, row_mask, c_lo1, KV_FMT)

        amax = tl.maximum(
            tl.maximum(tl.max(tl.abs(x_hi), axis=1), tl.max(tl.abs(x_lo0), axis=1)),
            tl.max(tl.abs(x_lo1), axis=1),
        )
        prescale = _tq_prescale(amax)

        # Group 0: high-bit outlier group (G_HI channels at BITS0)
        xs_hi = x_hi * prescale[:, None]
        norm_hi = tl.sum(xs_hi * xs_hi, axis=1)
        inv_norm_hi = tl.where(
            norm_hi > 0, tl.sqrt(G_HI * 1.0) * tl.math.rsqrt(norm_hi), 0.0
        )
        h_hi = xs_hi.to(tl.float16)
        dot_yc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        dot_cc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for j in range(G_HI // C):
            cols = j * C + tl.arange(0, C)
            w_tile = tl.load(w_enc_ptr + r_hi_offs[:, None] * D + cols[None, :])
            y = tl.dot(h_hi, w_tile, out_dtype=tl.float32)
            code, cent = _tq_quantize(y * inv_norm_hi[:, None], BITS0, CB0)
            dot_yc += tl.sum(y * cent, axis=1)
            dot_cc += tl.sum(cent * cent, axis=1)
            _tq_store_codes(
                cold_base,
                code,
                j,
                cold_rows,
                row_mask,
                OFF_A0,
                W_A0,
                OFF_A1,
                W_A1,
                ROWS,
                BLOCK_M,
                C,
            )
        alpha_hi = tl.where(dot_cc > 0, dot_yc / dot_cc, 0.0)
        tl.store(
            scale_ptr + cold_rows, (alpha_hi / prescale).to(tl.bfloat16), mask=row_mask
        )

        # Group 1: regular group (G_LO = R0 + R1 channels at BITS1)
        xs_lo0 = x_lo0 * prescale[:, None]
        xs_lo1 = x_lo1 * prescale[:, None]
        norm_lo = tl.sum(xs_lo0 * xs_lo0, axis=1) + tl.sum(xs_lo1 * xs_lo1, axis=1)
        inv_norm_lo = tl.where(
            norm_lo > 0, tl.sqrt(G_LO * 1.0) * tl.math.rsqrt(norm_lo), 0.0
        )
        h_lo0 = xs_lo0.to(tl.float16)
        h_lo1 = xs_lo1.to(tl.float16)
        dot_yc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        dot_cc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for j in range(G_LO // C):
            cols = G_HI + j * C + tl.arange(0, C)
            w0 = tl.load(w_enc_ptr + r_lo0_offs[:, None] * D + cols[None, :])
            w1 = tl.load(w_enc_ptr + r_lo1_offs[:, None] * D + cols[None, :])
            y = tl.dot(h_lo0, w0, out_dtype=tl.float32) + tl.dot(
                h_lo1, w1, out_dtype=tl.float32
            )
            code, cent = _tq_quantize(y * inv_norm_lo[:, None], BITS1, CB1)
            dot_yc += tl.sum(y * cent, axis=1)
            dot_cc += tl.sum(cent * cent, axis=1)
            _tq_store_codes(
                cold_base,
                code,
                j,
                cold_rows,
                row_mask,
                OFF_B0,
                W_B0,
                OFF_B1,
                W_B1,
                ROWS,
                BLOCK_M,
                C,
            )
        alpha_lo = tl.where(dot_cc > 0, dot_yc / dot_cc, 0.0)
        tl.store(
            scale_ptr + ROWS + cold_rows,
            (alpha_lo / prescale).to(tl.bfloat16),
            mask=row_mask,
        )


@triton.jit
def _tq_decode_fractional_kernel(
    src_pages_ptr,
    dst_pages_ptr,
    hot_kv_ptrs,
    hot_sc_ptrs,
    cold_kv_ptrs,
    w_dec_ptr,
    lut_ptr,
    num_kv_heads,
    D: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    ROWS: tl.constexpr,
    SUB_ROWS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    C: tl.constexpr,
    COLD_PLANE_BYTES: tl.constexpr,
    OFF_A0: tl.constexpr,
    W_A0: tl.constexpr,
    OFF_A1: tl.constexpr,
    W_A1: tl.constexpr,
    OFF_B0: tl.constexpr,
    W_B0: tl.constexpr,
    OFF_B1: tl.constexpr,
    W_B1: tl.constexpr,
    OFF_SCALE: tl.constexpr,
    OFF_MASK: tl.constexpr,
    KV_FMT: tl.constexpr,
    HOT_ELEM: tl.constexpr,
) -> None:
    """Decode one KV head of one plane of one fractional TurboQuant cold page directly into hot GPU KV."""
    G_HI: tl.constexpr = D // 4
    G_LO: tl.constexpr = 3 * D // 4
    R0: tl.constexpr = D // 2
    R1: tl.constexpr = D // 4

    p_idx = tl.program_id(0)
    plane = tl.program_id(1)
    head = tl.program_id(2)

    src_page = tl.load(src_pages_ptr + p_idx).to(tl.int64)
    dst_page = tl.load(dst_pages_ptr + p_idx).to(tl.int64)

    hot_kv_base = tl.load(hot_kv_ptrs + plane).to(tl.pointer_type(HOT_ELEM))
    hot_sc_base = tl.load(hot_sc_ptrs + plane).to(tl.pointer_type(tl.float32))
    cold_base = (
        tl.load(cold_kv_ptrs + plane).to(tl.pointer_type(tl.uint8))
        + src_page * COLD_PLANE_BYTES
    )

    mask_ptr = cold_base + OFF_MASK + head * (D // 8)
    sorted_ch = _tq_sort_mask_channels(mask_ptr, D)
    c_hi = tl.gather(sorted_ch, tl.arange(0, G_HI), axis=0)
    c_lo0 = tl.gather(sorted_ch, G_HI + tl.arange(0, R0), axis=0)
    c_lo1 = tl.gather(sorted_ch, G_HI + R0 + tl.arange(0, R1), axis=0)

    lane = tl.arange(0, BLOCK_M)
    row_mask = lane < SUB_ROWS
    scale_ptr = (cold_base + OFF_SCALE).to(tl.pointer_type(tl.bfloat16))
    c_hi_cols = tl.arange(0, G_HI)
    c_lo0_cols = G_HI + tl.arange(0, R0)
    c_lo1_cols = G_HI + R0 + tl.arange(0, R1)

    for part in range(PAGE_SIZE // SUB_ROWS):
        tok = part * SUB_ROWS + lane
        cold_rows = head * PAGE_SIZE + tok
        slot = dst_page * PAGE_SIZE + tok
        row_kv_ptr = hot_kv_base + (slot * num_kv_heads + head) * D

        alpha_hi = tl.load(scale_ptr + cold_rows, mask=row_mask, other=0.0).to(
            tl.float32
        )
        alpha_lo = tl.load(scale_ptr + ROWS + cold_rows, mask=row_mask, other=0.0).to(
            tl.float32
        )

        # Inverse rotate high-bit centroids in fp16 then scale by fp32 alpha_hi (zero overflow).
        a_hi = tl.zeros((BLOCK_M, G_HI), dtype=tl.float32)
        for j in range(G_HI // C):
            code = _tq_load_codes(
                cold_base,
                j,
                cold_rows,
                row_mask,
                OFF_A0,
                W_A0,
                OFF_A1,
                W_A1,
                ROWS,
                BLOCK_M,
                C,
            )
            cent = tl.load(lut_ptr + code).to(tl.float16)
            krows = j * C + tl.arange(0, C)
            wt = tl.load(w_dec_ptr + krows[:, None] * D + c_hi_cols[None, :])
            a_hi += tl.dot(cent, wt, out_dtype=tl.float32)
        a_hi = a_hi * alpha_hi[:, None]

        # Inverse rotate regular centroids in fp16 then scale by fp32 alpha_lo.
        a_lo0 = tl.zeros((BLOCK_M, R0), dtype=tl.float32)
        a_lo1 = tl.zeros((BLOCK_M, R1), dtype=tl.float32)
        for j in range(G_LO // C):
            code = _tq_load_codes(
                cold_base,
                j,
                cold_rows,
                row_mask,
                OFF_B0,
                W_B0,
                OFF_B1,
                W_B1,
                ROWS,
                BLOCK_M,
                C,
            )
            cent = tl.load(lut_ptr + 16 + code).to(tl.float16)
            krows = G_HI + j * C + tl.arange(0, C)
            wt0 = tl.load(w_dec_ptr + krows[:, None] * D + c_lo0_cols[None, :])
            wt1 = tl.load(w_dec_ptr + krows[:, None] * D + c_lo1_cols[None, :])
            a_lo0 += tl.dot(cent, wt0, out_dtype=tl.float32)
            a_lo1 += tl.dot(cent, wt1, out_dtype=tl.float32)
        a_lo0 = a_lo0 * alpha_lo[:, None]
        a_lo1 = a_lo1 * alpha_lo[:, None]

        if KV_FMT == "none":
            inv_scale = tl.full((BLOCK_M,), 1.0, dtype=tl.float32)
        else:
            amax = tl.maximum(
                tl.maximum(tl.max(tl.abs(a_hi), axis=1), tl.max(tl.abs(a_lo0), axis=1)),
                tl.max(tl.abs(a_lo1), axis=1),
            )
            amax = tl.maximum(amax, 1e-10)
            denom = 448.0 if KV_FMT == "fp8_per_token_head" else 127.0
            row_scale = amax / denom
            inv_scale = 1.0 / row_scale
            tl.store(hot_sc_base + slot * num_kv_heads + head, row_scale, mask=row_mask)

        _tq_store_hot_channels(
            row_kv_ptr, row_mask, a_hi, inv_scale, c_hi, KV_FMT, HOT_ELEM
        )
        _tq_store_hot_channels(
            row_kv_ptr, row_mask, a_lo0, inv_scale, c_lo0, KV_FMT, HOT_ELEM
        )
        _tq_store_hot_channels(
            row_kv_ptr, row_mask, a_lo1, inv_scale, c_lo1, KV_FMT, HOT_ELEM
        )


@triton.jit
def _tq_encode_integer_kernel(
    src_pages_ptr,
    dst_pages_ptr,
    hot_kv_ptrs,
    hot_sc_ptrs,
    cold_kv_ptrs,
    w_enc_ptr,
    num_kv_heads,
    D: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    ROWS: tl.constexpr,
    SUB_ROWS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    C: tl.constexpr,
    COLD_PLANE_BYTES: tl.constexpr,
    BITS0: tl.constexpr,
    CB0: tl.constexpr,
    OFF_A0: tl.constexpr,
    W_A0: tl.constexpr,
    OFF_A1: tl.constexpr,
    W_A1: tl.constexpr,
    OFF_SCALE: tl.constexpr,
    KV_FMT: tl.constexpr,
    HOT_ELEM: tl.constexpr,
) -> None:
    """Encode one KV head of one plane of one QSA page into integer TurboQuant (2/3/4-bit)."""
    p_idx = tl.program_id(0)
    plane = tl.program_id(1)
    head = tl.program_id(2)

    src_page = tl.load(src_pages_ptr + p_idx).to(tl.int64)
    dst_page = tl.load(dst_pages_ptr + p_idx).to(tl.int64)

    hot_kv_base = tl.load(hot_kv_ptrs + plane).to(tl.pointer_type(HOT_ELEM))
    hot_sc_base = tl.load(hot_sc_ptrs + plane).to(tl.pointer_type(tl.float32))
    cold_base = (
        tl.load(cold_kv_ptrs + plane).to(tl.pointer_type(tl.uint8))
        + dst_page * COLD_PLANE_BYTES
    )

    lane = tl.arange(0, BLOCK_M)
    row_mask = lane < SUB_ROWS
    scale_ptr = (cold_base + OFF_SCALE).to(tl.pointer_type(tl.bfloat16))
    dims = tl.arange(0, D)

    for part in range(PAGE_SIZE // SUB_ROWS):
        tok = part * SUB_ROWS + lane
        cold_rows = head * PAGE_SIZE + tok
        slot = src_page * PAGE_SIZE + tok
        row_kv_ptr = hot_kv_base + (slot * num_kv_heads + head) * D
        if KV_FMT == "none":
            row_scale = tl.full((BLOCK_M,), 1.0, dtype=tl.float32)
        else:
            row_scale = tl.load(
                hot_sc_base + slot * num_kv_heads + head, mask=row_mask, other=0.0
            )
        x = _tq_load_hot_channels(row_kv_ptr, row_scale, row_mask, dims, KV_FMT)
        prescale = _tq_prescale(tl.max(tl.abs(x), axis=1))
        xs = x * prescale[:, None]
        norm = tl.sum(xs * xs, axis=1)
        inv_norm = tl.where(norm > 0, tl.sqrt(D * 1.0) * tl.math.rsqrt(norm), 0.0)
        hx = xs.to(tl.float16)

        dot_yc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        dot_cc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for j in range(D // C):
            cols = j * C + tl.arange(0, C)
            w_tile = tl.load(w_enc_ptr + dims[:, None] * D + cols[None, :])
            y = tl.dot(hx, w_tile, out_dtype=tl.float32)
            code, cent = _tq_quantize(y * inv_norm[:, None], BITS0, CB0)
            dot_yc += tl.sum(y * cent, axis=1)
            dot_cc += tl.sum(cent * cent, axis=1)
            _tq_store_codes(
                cold_base,
                code,
                j,
                cold_rows,
                row_mask,
                OFF_A0,
                W_A0,
                OFF_A1,
                W_A1,
                ROWS,
                BLOCK_M,
                C,
            )
        alpha = tl.where(dot_cc > 0, dot_yc / dot_cc, 0.0)
        tl.store(
            scale_ptr + cold_rows, (alpha / prescale).to(tl.bfloat16), mask=row_mask
        )


@triton.jit
def _tq_decode_integer_kernel(
    src_pages_ptr,
    dst_pages_ptr,
    hot_kv_ptrs,
    hot_sc_ptrs,
    cold_kv_ptrs,
    w_dec_ptr,
    lut_ptr,
    num_kv_heads,
    D: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    ROWS: tl.constexpr,
    SUB_ROWS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    C: tl.constexpr,
    COLD_PLANE_BYTES: tl.constexpr,
    OFF_A0: tl.constexpr,
    W_A0: tl.constexpr,
    OFF_A1: tl.constexpr,
    W_A1: tl.constexpr,
    OFF_SCALE: tl.constexpr,
    KV_FMT: tl.constexpr,
    HOT_ELEM: tl.constexpr,
) -> None:
    """Decode one KV head of one plane of one integer TurboQuant cold page directly into hot GPU KV."""
    p_idx = tl.program_id(0)
    plane = tl.program_id(1)
    head = tl.program_id(2)

    src_page = tl.load(src_pages_ptr + p_idx).to(tl.int64)
    dst_page = tl.load(dst_pages_ptr + p_idx).to(tl.int64)

    hot_kv_base = tl.load(hot_kv_ptrs + plane).to(tl.pointer_type(HOT_ELEM))
    hot_sc_base = tl.load(hot_sc_ptrs + plane).to(tl.pointer_type(tl.float32))
    cold_base = (
        tl.load(cold_kv_ptrs + plane).to(tl.pointer_type(tl.uint8))
        + src_page * COLD_PLANE_BYTES
    )

    lane = tl.arange(0, BLOCK_M)
    row_mask = lane < SUB_ROWS
    scale_ptr = (cold_base + OFF_SCALE).to(tl.pointer_type(tl.bfloat16))
    dims = tl.arange(0, D)

    for part in range(PAGE_SIZE // SUB_ROWS):
        tok = part * SUB_ROWS + lane
        cold_rows = head * PAGE_SIZE + tok
        slot = dst_page * PAGE_SIZE + tok
        row_kv_ptr = hot_kv_base + (slot * num_kv_heads + head) * D
        alpha = tl.load(scale_ptr + cold_rows, mask=row_mask, other=0.0).to(tl.float32)

        acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)
        for j in range(D // C):
            code = _tq_load_codes(
                cold_base,
                j,
                cold_rows,
                row_mask,
                OFF_A0,
                W_A0,
                OFF_A1,
                W_A1,
                ROWS,
                BLOCK_M,
                C,
            )
            cent = tl.load(lut_ptr + code).to(tl.float16)
            krows = j * C + tl.arange(0, C)
            wt = tl.load(w_dec_ptr + krows[:, None] * D + dims[None, :])
            acc += tl.dot(cent, wt, out_dtype=tl.float32)
        acc = acc * alpha[:, None]

        if KV_FMT == "none":
            inv_scale = tl.full((BLOCK_M,), 1.0, dtype=tl.float32)
        else:
            amax = tl.maximum(tl.max(tl.abs(acc), axis=1), 1e-10)
            denom = 448.0 if KV_FMT == "fp8_per_token_head" else 127.0
            row_scale = amax / denom
            inv_scale = 1.0 / row_scale
            tl.store(hot_sc_base + slot * num_kv_heads + head, row_scale, mask=row_mask)

        _tq_store_hot_channels(
            row_kv_ptr, row_mask, acc, inv_scale, dims, KV_FMT, HOT_ELEM
        )


# ---------------------------------------------------------------------------
# Pure-PyTorch CPU codec (shares the exact same binary layout for CPU tests & fallback)
# ---------------------------------------------------------------------------


def _pack_bits_cpu(codes: torch.Tensor, width: int) -> torch.Tensor:
    """Pack ``[rows, C]`` int32 codes of ``width`` bits into ``[rows, C * width // 8]`` uint8."""
    k = 8 // width
    rows, c = codes.shape
    grouped = codes.view(rows, c // k, k)
    shifts = torch.arange(k, dtype=torch.int32) * width
    return (grouped << shifts).sum(dim=-1).to(torch.uint8)


def _unpack_bits_cpu(packed: torch.Tensor, width: int) -> torch.Tensor:
    k = 8 // width
    rows = packed.shape[0]
    shifts = torch.arange(k, dtype=torch.int32) * width
    fields = (packed.to(torch.int32).unsqueeze(-1) >> shifts) & ((1 << width) - 1)
    return fields.reshape(rows, -1)


def _mask_to_sorted_channels_cpu(mask_bytes: torch.Tensor, dim: int) -> torch.Tensor:
    bits = ((mask_bytes.to(torch.int32).unsqueeze(-1) >> torch.arange(8)) & 1).reshape(
        dim
    )
    high = torch.nonzero(bits == 1, as_tuple=False).flatten()
    low = torch.nonzero(bits == 0, as_tuple=False).flatten()
    return torch.cat([high, low], dim=0).to(torch.int64)


def _channels_to_mask_cpu(high_channels: torch.Tensor, dim: int) -> torch.Tensor:
    bits = torch.zeros(dim, dtype=torch.uint8)
    bits[high_channels.long()] = 1
    packed = (bits.view(dim // 8, 8).to(torch.int32) << torch.arange(8)).sum(dim=-1)
    return packed.to(torch.uint8)


def _dequantize_hot_rows_cpu(
    raw: torch.Tensor, scale: torch.Tensor | None, kv_format: KVFormat
) -> torch.Tensor:
    if kv_format.name == "none":
        return raw.to(torch.float32)
    if kv_format.name == "fp8_per_token_head":
        vals = raw.view(torch.float8_e4m3fn).to(torch.float32)
        return vals * scale.to(torch.float32)
    return raw.to(torch.float32) * scale.to(torch.float32)


def _quantize_hot_rows_cpu(
    vals: torch.Tensor, kv_format: KVFormat, hot_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if kv_format.name == "none":
        if hot_dtype == torch.float16:
            vals = vals.clamp(-65504.0, 65504.0)
        return vals.to(hot_dtype), None
    amax = vals.abs().amax(dim=-1, keepdim=True).clamp_min(1e-10)
    if kv_format.name == "fp8_per_token_head":
        scale = amax / 448.0
        q = (
            (vals / scale)
            .clamp(-448.0, 448.0)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
        return q, scale
    scale = amax / 127.0
    q = vals / scale
    codes = torch.where(q >= 0, q + 0.5, q - 0.5).clamp(-128.0, 127.0).to(torch.int8)
    return codes, scale


def _encode_group_cpu(
    x_scaled: torch.Tensor,
    w_block: torch.Tensor,
    bits: int,
    dim: int,
    chunk: int,
    cold_buf: torch.Tensor,
    off0: int,
    w0: int,
    off1: int,
    w1: int,
    row_slice: slice,
    total_rows: int,
) -> torch.Tensor:
    centroids, thresholds = lloyd_max_codebook(dim, bits)
    centroids_f = centroids.to(torch.float32)
    thresholds_f = thresholds.to(torch.float32)
    norm = (x_scaled * x_scaled).sum(dim=-1)
    inv_norm = torch.where(
        norm > 0, math.sqrt(dim) * torch.rsqrt(norm.clamp_min(1e-38)), 0.0
    )
    y = x_scaled.to(torch.float16).to(torch.float32) @ w_block.to(torch.float16).to(
        torch.float32
    )
    scaled_y = y * inv_norm.unsqueeze(-1)
    codes = torch.searchsorted(thresholds_f, scaled_y).to(torch.int32)
    cent = centroids_f[codes.long()]
    dot_yc = (y * cent).sum(dim=-1)
    dot_cc = (cent * cent).sum(dim=-1)
    alpha = torch.where(dot_cc > 0, dot_yc / dot_cc.clamp_min(1e-38), 0.0)

    cb0 = chunk * w0 // 8
    cb1 = chunk * w1 // 8 if w1 > 0 else 0
    for j in range(dim // chunk):
        c_chunk = codes[:, j * chunk : (j + 1) * chunk]
        p0 = _pack_bits_cpu(c_chunk & ((1 << w0) - 1), w0)
        start0 = off0 + j * total_rows * cb0
        cold_buf[start0 : start0 + total_rows * cb0].view(total_rows, cb0)[
            row_slice
        ].copy_(p0)
        if w1 > 0:
            p1 = _pack_bits_cpu(c_chunk >> w0, w1)
            start1 = off1 + j * total_rows * cb1
            cold_buf[start1 : start1 + total_rows * cb1].view(total_rows, cb1)[
                row_slice
            ].copy_(p1)
    return alpha


def _decode_group_cpu(
    cold_buf: torch.Tensor,
    w_block_t: torch.Tensor,
    alpha: torch.Tensor,
    bits: int,
    dim: int,
    chunk: int,
    off0: int,
    w0: int,
    off1: int,
    w1: int,
    row_slice: slice,
    total_rows: int,
) -> torch.Tensor:
    centroids, _ = lloyd_max_codebook(dim, bits)
    centroids_f = centroids.to(torch.float32)
    cb0 = chunk * w0 // 8
    cb1 = chunk * w1 // 8 if w1 > 0 else 0
    chunks_cent: list[torch.Tensor] = []
    for j in range(dim // chunk):
        start0 = off0 + j * total_rows * cb0
        low = cold_buf[start0 : start0 + total_rows * cb0].view(total_rows, cb0)[
            row_slice
        ]
        code = _unpack_bits_cpu(low, w0)
        if w1 > 0:
            start1 = off1 + j * total_rows * cb1
            high = cold_buf[start1 : start1 + total_rows * cb1].view(total_rows, cb1)[
                row_slice
            ]
            code |= _unpack_bits_cpu(high, w1) << w0
        chunks_cent.append(centroids_f[code.long()].to(torch.float16).to(torch.float32))
    cent_all = torch.cat(chunks_cent, dim=-1)
    rec = cent_all @ w_block_t.to(torch.float16).to(torch.float32)
    return rec * alpha.unsqueeze(-1)


def _prescale_cpu(amax: torch.Tensor) -> torch.Tensor:
    bits = amax.to(torch.float32).view(torch.int32)
    exp = (bits >> 23) & 0xFF
    ps_bits = torch.clamp(254 - exp, min=1) << 23
    return ps_bits.to(torch.int32).view(torch.float32)


def _choose_channel_split(
    x_rows: torch.Tensor, high_dim: int
) -> tuple[torch.Tensor, bool]:
    """Choose the ``high_dim`` highest-energy channels over finite rows (ties -> lowest index)."""
    finite = torch.isfinite(x_rows).all(dim=-1)
    if not finite.any():
        return torch.arange(high_dim, dtype=torch.int64, device=x_rows.device), False
    xf = x_rows[finite].to(torch.float32)
    amax = xf.abs().amax(dim=-1)
    ps = _prescale_cpu(amax.cpu()).to(xf.device)
    xs = xf * ps.unsqueeze(-1)
    energy = (xs * xs).sum(dim=0)
    if float(energy.sum().item()) <= 0.0:
        return torch.arange(high_dim, dtype=torch.int64, device=x_rows.device), False
    # Stable descending sort keeps lowest channel index on ties.
    order = torch.argsort(-energy, stable=True)
    return order[:high_dim].sort().values, True


# ---------------------------------------------------------------------------
# _TurboQuantHostArena: drop-in replacement for _QSAHostArena when opted in
# ---------------------------------------------------------------------------


def _thp_defrag_allows_madvise(
    sysfs_path: str = "/sys/kernel/mm/transparent_hugepage/defrag",
) -> bool:
    if os.environ.get("FREETOKEN_THP_FORCE", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return True
    try:
        with open(sysfs_path, encoding="utf-8") as fh:
            text = fh.read()
    except OSError:
        return False
    return "[defer]" in text or "[never]" in text


def _coalesce_page_runs(src: list[int], dst: list[int]) -> list[tuple[int, int, int]]:
    if not src:
        return []
    runs: list[tuple[int, int, int]] = []
    s0, d0, n = int(src[0]), int(dst[0]), 1
    for i in range(1, len(src)):
        si, di = int(src[i]), int(dst[i])
        if si == s0 + n and di == d0 + n:
            n += 1
        else:
            runs.append((s0, d0, n))
            s0, d0, n = si, di, 1
    runs.append((s0, d0, n))
    return runs


class _TurboQuantHostArena:
    """Bank-major pinned host arena storing K/V planes with TurboQuant and aux banks losslessly.

    Matches ``_QSAHostArena``'s full public contract (``to_host``, ``from_host``, ``fence``,
    ``refresh_device_banks``, ``close_pins``, ``bytes_per_page``, ``host_banks``).
    """

    def __init__(
        self,
        num_host_pages: int,
        kv_buffer: torch.Tensor,
        scale_buffer: torch.Tensor | None,
        aux_dev_banks: list[torch.Tensor],
        *,
        kv_format: KVFormat,
        bits: float = 3.5,
        seed: int = _DEFAULT_SEED,
        device: torch.device,
        pin_memory: bool,
        engine_stream: torch.cuda.Stream | None = None,
    ) -> None:
        kv_kinds, num_layers, _pages, page_size, num_kv_heads, head_dim = (
            kv_buffer.shape
        )
        self.num_host_pages = num_host_pages
        self.num_planes = kv_kinds * num_layers
        self.kv_kinds = kv_kinds
        self.num_layers = num_layers
        self.page_size = page_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.kv_format = kv_format
        self.hot_dtype = kv_buffer.dtype
        self.bits = float(bits)
        self.seed = int(seed)
        self.device = device
        self.engine_stream = engine_stream
        self.copy_stream = (
            torch.cuda.Stream(device=device) if device.type == "cuda" else None
        )
        self.pending_d2h = False
        self._pinned_spans: list[tuple[int, int]] = []

        self.layout = TurboQuantLayout(
            head_dim=head_dim,
            page_size=page_size,
            num_kv_heads=num_kv_heads,
            bits=self.bits,
        )
        self._regions = self.layout.regions()
        self.cold_plane_bytes = self.layout.plane_bytes

        # Host banks: [num_planes compressed KV uint8 banks] + [lossless aux banks (cmp_k, rope)]
        self.aux_feat_elems = [int(b.shape[1]) for b in aux_dev_banks]
        self.aux_dtypes = [b.dtype for b in aux_dev_banks]
        self.aux_feat_bytes = [
            n * dt.itemsize
            for n, dt in zip(self.aux_feat_elems, self.aux_dtypes, strict=True)
        ]
        bank_dtypes = [torch.uint8] * self.num_planes + self.aux_dtypes
        bank_elems = [self.cold_plane_bytes] * self.num_planes + self.aux_feat_elems
        bank_bytes = [self.cold_plane_bytes] * self.num_planes + self.aux_feat_bytes
        self.bytes_per_page = sum(bank_bytes)

        offsets: list[int] = []
        spans: list[int] = []
        cursor = 0
        for fb in bank_bytes:
            cursor = _align_up(cursor, _BLK)
            offsets.append(cursor)
            span = num_host_pages * fb
            spans.append(span)
            cursor += span
        asize = max(_BLK, _align_up(cursor, _BLK))
        self._buf = mmap.mmap(-1, asize)
        if _thp_defrag_allows_madvise():
            madv_hp = getattr(mmap, "MADV_HUGEPAGE", 14)
            try:
                self._buf.madvise(madv_hp)
            except OSError:
                pass
        self.addr = ctypes.addressof(ctypes.c_char.from_buffer(self._buf))
        torch.frombuffer(self._buf, dtype=torch.uint8, count=asize).zero_()

        mv = memoryview(self._buf)
        self.host_banks: list[torch.Tensor] = [
            torch.frombuffer(
                mv[off : off + span], dtype=dt, count=num_host_pages * elems
            ).view(num_host_pages, elems)
            for off, span, dt, elems in zip(
                offsets, spans, bank_dtypes, bank_elems, strict=True
            )
        ]
        self.cold_kv_banks = self.host_banks[: self.num_planes]
        self.aux_host_banks = self.host_banks[self.num_planes :]

        skip_pin = os.environ.get("FREETOKEN_SKIP_BANK_PIN", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        self.pinned = False
        if pin_memory and device.type == "cuda" and not skip_pin:
            self._pin_bank_groups(offsets, spans, asize)
            self.pinned = True

        # Deterministic rotation matrices, codebooks, and per-(plane, head) fractional channel splits.
        self._w_enc, self._w_dec = _build_rotations(self.layout, self.seed, device)
        self._lut = _build_lut(self.layout, device)
        self._split_mask_cpu = torch.zeros(
            self.num_planes, num_kv_heads, head_dim // 8, dtype=torch.uint8
        )
        if self.layout.fractional:
            default_mask = _channels_to_mask_cpu(
                torch.arange(head_dim // 4, dtype=torch.int64), head_dim
            )
            self._split_mask_cpu[:] = default_mask
        self._split_mask_dev = (
            self._split_mask_cpu.to(device)
            if device.type == "cuda"
            else self._split_mask_cpu
        )
        self._split_chosen = [
            [not self.layout.fractional for _ in range(num_kv_heads)]
            for _ in range(self.num_planes)
        ]
        self._all_splits_chosen = not self.layout.fractional

        # Precompute Triton compile-time codebook tuples.
        dims = self.layout.group_dims
        gbits = self.layout.group_bits
        self._cb0 = _codebook_constants(dims[0], gbits[0])
        self._cb1 = (
            _codebook_constants(dims[1], gbits[1])
            if self.layout.fractional
            else self._cb0
        )

        self._gpu_codec_ok = False
        self._aux_multi_h2d_ok = False
        self._batch_memcpy_ok: bool | None = None
        self.h2d_blocks = 8
        self.refresh_device_tensors(kv_buffer, scale_buffer, aux_dev_banks)

    def _pin_bank_groups(
        self, offsets: list[int], spans: list[int], asize: int
    ) -> None:
        from freetoken.kernel.pinned import host_register
        from freetoken.moe.host_banks import PinFailed, charge_pin, refund_pin

        groups: list[tuple[int, int]] = []
        g_start = 0
        for off, span in zip(offsets, spans, strict=True):
            bank_end = _align_up(off + span, _BLK)
            if bank_end - g_start > _PIN_GROUP_BYTES and off > g_start:
                g_end = _align_up(off, _BLK)
                groups.append((g_start, g_end - g_start))
                g_start = g_end
        if asize > g_start:
            groups.append((g_start, asize - g_start))

        try:
            for g_off, g_len in groups:
                charge_pin(g_len)
                try:
                    host_register(self.addr + g_off, g_len)
                except RuntimeError as exc:
                    refund_pin(g_len)
                    raise PinFailed(
                        f"cudaHostRegister failed for {g_len / 2**30:.1f} GiB TurboQuant host arena"
                    ) from exc
                self._pinned_spans.append((self.addr + g_off, g_len))
        except BaseException:
            self.close_pins()
            raise

    def close_pins(self) -> None:
        if not self._pinned_spans:
            return
        if self.device.type == "cuda":
            if self.copy_stream is not None:
                self.copy_stream.synchronize()
            if self.engine_stream is not None:
                self.engine_stream.synchronize()
            else:
                torch.cuda.synchronize(self.device)
            self.pending_d2h = False
        from freetoken.kernel.pinned import host_unregister
        from freetoken.moe.host_banks import refund_pin

        for ptr, span in reversed(self._pinned_spans):
            host_unregister(ptr)
            refund_pin(span)
        self._pinned_spans.clear()
        self.pinned = False

    def __del__(self) -> None:
        try:
            self.close_pins()
        except Exception:
            pass

    def refresh_device_tensors(
        self,
        kv_buffer: torch.Tensor,
        scale_buffer: torch.Tensor | None,
        aux_dev_banks: list[torch.Tensor],
    ) -> None:
        self._kv_buffer = kv_buffer
        self._scale_buffer = scale_buffer
        self.aux_dev_banks = aux_dev_banks
        self.dev_banks = aux_dev_banks
        self._kv_planes = [
            kv_buffer[kv_idx, layer_idx]
            for kv_idx in range(self.kv_kinds)
            for layer_idx in range(self.num_layers)
        ]
        self._sc_planes: list[torch.Tensor | None] = (
            [
                scale_buffer[kv_idx, layer_idx]
                for kv_idx in range(self.kv_kinds)
                for layer_idx in range(self.num_layers)
            ]
            if scale_buffer is not None
            else [None] * self.num_planes
        )
        self._gpu_codec_ok = False
        self._aux_multi_h2d_ok = False
        if self.device.type != "cuda" or not self.pinned:
            return
        from freetoken.kernel.fast_index_copy import default_blocks_per_bank
        from freetoken.kernel.pinned import device_ptr

        hot_kv_ptrs = [p.data_ptr() for p in self._kv_planes]
        hot_sc_ptrs = [
            (s.data_ptr() if s is not None else hot_kv_ptrs[i])
            for i, s in enumerate(self._sc_planes)
        ]
        cold_kv_ptrs = [device_ptr(h) for h in self.cold_kv_banks]
        self._hot_kv_ptrs = torch.tensor(
            hot_kv_ptrs, dtype=torch.int64, device=self.device
        )
        self._hot_sc_ptrs = torch.tensor(
            hot_sc_ptrs, dtype=torch.int64, device=self.device
        )
        self._cold_kv_ptrs = torch.tensor(
            cold_kv_ptrs, dtype=torch.int64, device=self.device
        )
        self._gpu_codec_ok = True

        if self.aux_dev_banks:
            aux_dev_ptrs = [b.data_ptr() for b in self.aux_dev_banks]
            aux_host_ptrs = [device_ptr(h) for h in self.aux_host_banks]
            if (
                all(fb % 16 == 0 for fb in self.aux_feat_bytes)
                and all(p % 16 == 0 for p in aux_dev_ptrs)
                and all(p % 16 == 0 for p in aux_host_ptrs)
            ):
                self._aux_dev_ptrs = torch.tensor(
                    aux_dev_ptrs, dtype=torch.int64, device=self.device
                )
                self._aux_host_ptrs = torch.tensor(
                    aux_host_ptrs, dtype=torch.int64, device=self.device
                )
                self._aux_feat_bytes_t = torch.tensor(
                    self.aux_feat_bytes, dtype=torch.int64, device=self.device
                )
                self.h2d_blocks = default_blocks_per_bank(self.device)
                self._aux_multi_h2d_ok = True

    def _maybe_choose_splits(self, src_pages: list[int]) -> None:
        if self._all_splits_chosen:
            return
        if self.device.type == "cuda":
            cur = torch.cuda.current_stream(self.device)
            if self.engine_stream is not None and self.engine_stream != cur:
                cur.wait_stream(self.engine_stream)
        d_hi = self.head_dim // 4
        vote_pages = src_pages[: max(1, 1024 // self.page_size)]
        all_done = True
        updated = False
        for plane in range(self.num_planes):
            kv_plane = self._kv_planes[plane]
            sc_plane = self._sc_planes[plane]
            for head in range(self.num_kv_heads):
                if self._split_chosen[plane][head]:
                    continue
                chunks = []
                for p in vote_pages:
                    raw = kv_plane[p, :, head, :].to("cpu")
                    sc = (
                        sc_plane[
                            p * self.page_size : (p + 1) * self.page_size, head
                        ].to("cpu")
                        if sc_plane is not None
                        else None
                    )
                    chunks.append(_dequantize_hot_rows_cpu(raw, sc, self.kv_format))
                x_rows = torch.cat(chunks, dim=0)
                hi_ch, chosen = _choose_channel_split(x_rows, d_hi)
                if chosen:
                    self._split_mask_cpu[plane, head].copy_(
                        _channels_to_mask_cpu(hi_ch, self.head_dim)
                    )
                    self._split_chosen[plane][head] = True
                    updated = True
                else:
                    all_done = False
        if updated and self.device.type == "cuda":
            self._split_mask_dev.copy_(self._split_mask_cpu, non_blocking=False)
        self._all_splits_chosen = all_done

    def _triton_hot_elem(self):
        if self.kv_format.name == "fp8_per_token_head":
            return tl.uint8
        if self.kv_format.name == "int8_per_token_head":
            return tl.int8
        return tl.bfloat16 if self.hot_dtype == torch.bfloat16 else tl.float16

    def _encode_pages_cpu(
        self, src_pages: list[int], dst_host_pages: list[int]
    ) -> None:
        reg = self._regions
        d = self.head_dim
        ps = self.page_size
        rows = self.layout.rows
        chunk = self.layout.chunk_size
        w_enc_cpu = self._w_enc.to("cpu")
        for s_page, d_page in zip(src_pages, dst_host_pages, strict=True):
            for plane in range(self.num_planes):
                kv_plane = self._kv_planes[plane]
                sc_plane = self._sc_planes[plane]
                cold_buf = self.cold_kv_banks[plane][d_page]
                scales_view = cold_buf[
                    reg["scale"] : reg["scale"] + rows * 2 * len(self.layout.group_dims)
                ].view(torch.bfloat16)
                for head in range(self.num_kv_heads):
                    raw = kv_plane[s_page, :, head, :].to("cpu")
                    sc = (
                        sc_plane[s_page * ps : (s_page + 1) * ps, head].to("cpu")
                        if sc_plane is not None
                        else None
                    )
                    x = _dequantize_hot_rows_cpu(raw, sc, self.kv_format)
                    prescale = _prescale_cpu(x.abs().amax(dim=-1))
                    row_sl = slice(head * ps, (head + 1) * ps)
                    if self.layout.fractional:
                        d_hi, d_lo = self.layout.group_dims
                        b0, b1 = self.layout.group_bits
                        (w_a0, w_a1), (w_b0, w_b1) = self.layout.bit_planes
                        mask = self._split_mask_cpu[plane, head]
                        m_off = reg["mask"] + head * (d // 8)
                        cold_buf[m_off : m_off + d // 8].copy_(mask)
                        ch = _mask_to_sorted_channels_cpu(mask, d)
                        x_hi = x[:, ch[:d_hi]] * prescale.unsqueeze(-1)
                        x_lo = x[:, ch[d_hi:]] * prescale.unsqueeze(-1)
                        a_hi = _encode_group_cpu(
                            x_hi,
                            w_enc_cpu[:d_hi, :d_hi],
                            b0,
                            d_hi,
                            chunk,
                            cold_buf,
                            reg["A0"],
                            w_a0,
                            reg["A1"],
                            w_a1,
                            row_sl,
                            rows,
                        )
                        a_lo = _encode_group_cpu(
                            x_lo,
                            w_enc_cpu[d_hi:, d_hi:],
                            b1,
                            d_lo,
                            chunk,
                            cold_buf,
                            reg["B0"],
                            w_b0,
                            reg["B1"],
                            w_b1,
                            row_sl,
                            rows,
                        )
                        scales_view[row_sl].copy_((a_hi / prescale).to(torch.bfloat16))
                        scales_view[rows + head * ps : rows + (head + 1) * ps].copy_(
                            (a_lo / prescale).to(torch.bfloat16)
                        )
                    else:
                        (b0,) = self.layout.group_bits
                        ((w_a0, w_a1),) = self.layout.bit_planes
                        a0 = _encode_group_cpu(
                            x * prescale.unsqueeze(-1),
                            w_enc_cpu,
                            b0,
                            d,
                            chunk,
                            cold_buf,
                            reg["A0"],
                            w_a0,
                            reg["A1"],
                            w_a1,
                            row_sl,
                            rows,
                        )
                        scales_view[row_sl].copy_((a0 / prescale).to(torch.bfloat16))

    def _decode_pages_cpu(
        self, src_host_pages: list[int], dst_pages: list[int]
    ) -> None:
        reg = self._regions
        d = self.head_dim
        ps = self.page_size
        rows = self.layout.rows
        chunk = self.layout.chunk_size
        w_dec_cpu = self._w_dec.to("cpu")
        for s_page, d_page in zip(src_host_pages, dst_pages, strict=True):
            for plane in range(self.num_planes):
                kv_plane = self._kv_planes[plane]
                sc_plane = self._sc_planes[plane]
                cold_buf = self.cold_kv_banks[plane][s_page]
                scales_view = cold_buf[
                    reg["scale"] : reg["scale"] + rows * 2 * len(self.layout.group_dims)
                ].view(torch.bfloat16)
                for head in range(self.num_kv_heads):
                    row_sl = slice(head * ps, (head + 1) * ps)
                    if self.layout.fractional:
                        d_hi, d_lo = self.layout.group_dims
                        b0, b1 = self.layout.group_bits
                        (w_a0, w_a1), (w_b0, w_b1) = self.layout.bit_planes
                        m_off = reg["mask"] + head * (d // 8)
                        mask = cold_buf[m_off : m_off + d // 8]
                        ch = _mask_to_sorted_channels_cpu(mask, d)
                        a_hi = scales_view[row_sl].to(torch.float32)
                        a_lo = scales_view[
                            rows + head * ps : rows + (head + 1) * ps
                        ].to(torch.float32)
                        rec_hi = _decode_group_cpu(
                            cold_buf,
                            w_dec_cpu[:d_hi, :d_hi],
                            a_hi,
                            b0,
                            d_hi,
                            chunk,
                            reg["A0"],
                            w_a0,
                            reg["A1"],
                            w_a1,
                            row_sl,
                            rows,
                        )
                        rec_lo = _decode_group_cpu(
                            cold_buf,
                            w_dec_cpu[d_hi:, d_hi:],
                            a_lo,
                            b1,
                            d_lo,
                            chunk,
                            reg["B0"],
                            w_b0,
                            reg["B1"],
                            w_b1,
                            row_sl,
                            rows,
                        )
                        rec = torch.empty(ps, d, dtype=torch.float32)
                        rec[:, ch[:d_hi]] = rec_hi
                        rec[:, ch[d_hi:]] = rec_lo
                    else:
                        (b0,) = self.layout.group_bits
                        ((w_a0, w_a1),) = self.layout.bit_planes
                        a0 = scales_view[row_sl].to(torch.float32)
                        rec = _decode_group_cpu(
                            cold_buf,
                            w_dec_cpu,
                            a0,
                            b0,
                            d,
                            chunk,
                            reg["A0"],
                            w_a0,
                            reg["A1"],
                            w_a1,
                            row_sl,
                            rows,
                        )
                    codes, scale = _quantize_hot_rows_cpu(
                        rec, self.kv_format, self.hot_dtype
                    )
                    kv_plane[d_page, :, head, :].copy_(codes.to(kv_plane.device))
                    if sc_plane is not None and scale is not None:
                        sc_plane[d_page * ps : (d_page + 1) * ps, head].copy_(
                            scale.to(sc_plane.device)
                        )

    def _launch_gpu_encode(
        self, src_pages: list[int], dst_host_pages: list[int]
    ) -> None:
        from freetoken.kernel.sm_upload import upload_step_tensor

        src_t = upload_step_tensor(
            torch.tensor(src_pages, dtype=torch.int32), self.device
        )
        dst_t = upload_step_tensor(
            torch.tensor(dst_host_pages, dtype=torch.int32), self.device
        )
        reg = self._regions
        sub_rows = min(self.page_size, 32)
        block_m = max(16, sub_rows)
        grid = (len(src_pages), self.num_planes, self.num_kv_heads)
        hot_elem = self._triton_hot_elem()
        if self.layout.fractional:
            (w_a0, w_a1), (w_b0, w_b1) = self.layout.bit_planes
            b0, b1 = self.layout.group_bits
            _tq_encode_fractional_kernel[grid](
                src_t,
                dst_t,
                self._hot_kv_ptrs,
                self._hot_sc_ptrs,
                self._cold_kv_ptrs,
                self._w_enc,
                self._split_mask_dev,
                self.num_kv_heads,
                D=self.head_dim,
                PAGE_SIZE=self.page_size,
                ROWS=self.layout.rows,
                SUB_ROWS=sub_rows,
                BLOCK_M=block_m,
                C=self.layout.chunk_size,
                COLD_PLANE_BYTES=self.cold_plane_bytes,
                BITS0=b0,
                CB0=self._cb0,
                BITS1=b1,
                CB1=self._cb1,
                OFF_A0=reg["A0"],
                W_A0=w_a0,
                OFF_A1=reg["A1"],
                W_A1=w_a1,
                OFF_B0=reg["B0"],
                W_B0=w_b0,
                OFF_B1=reg["B1"],
                W_B1=w_b1,
                OFF_SCALE=reg["scale"],
                OFF_MASK=reg["mask"],
                KV_FMT=self.kv_format.name,
                HOT_ELEM=hot_elem,
                num_warps=4,
                num_stages=1,
            )
        else:
            ((w_a0, w_a1),) = self.layout.bit_planes
            (b0,) = self.layout.group_bits
            _tq_encode_integer_kernel[grid](
                src_t,
                dst_t,
                self._hot_kv_ptrs,
                self._hot_sc_ptrs,
                self._cold_kv_ptrs,
                self._w_enc,
                self.num_kv_heads,
                D=self.head_dim,
                PAGE_SIZE=self.page_size,
                ROWS=self.layout.rows,
                SUB_ROWS=sub_rows,
                BLOCK_M=block_m,
                C=self.layout.chunk_size,
                COLD_PLANE_BYTES=self.cold_plane_bytes,
                BITS0=b0,
                CB0=self._cb0,
                OFF_A0=reg["A0"],
                W_A0=w_a0,
                OFF_A1=reg["A1"],
                W_A1=w_a1,
                OFF_SCALE=reg["scale"],
                KV_FMT=self.kv_format.name,
                HOT_ELEM=hot_elem,
                num_warps=4,
                num_stages=1,
            )

    def _launch_gpu_decode(
        self, src_host_pages: list[int], dst_pages: list[int]
    ) -> None:
        from freetoken.kernel.sm_upload import upload_step_tensor

        src_t = upload_step_tensor(
            torch.tensor(src_host_pages, dtype=torch.int32), self.device
        )
        dst_t = upload_step_tensor(
            torch.tensor(dst_pages, dtype=torch.int32), self.device
        )
        reg = self._regions
        sub_rows = min(self.page_size, 32)
        block_m = max(16, sub_rows)
        grid = (len(src_host_pages), self.num_planes, self.num_kv_heads)
        hot_elem = self._triton_hot_elem()
        if self.layout.fractional:
            (w_a0, w_a1), (w_b0, w_b1) = self.layout.bit_planes
            _tq_decode_fractional_kernel[grid](
                src_t,
                dst_t,
                self._hot_kv_ptrs,
                self._hot_sc_ptrs,
                self._cold_kv_ptrs,
                self._w_dec,
                self._lut,
                self.num_kv_heads,
                D=self.head_dim,
                PAGE_SIZE=self.page_size,
                ROWS=self.layout.rows,
                SUB_ROWS=sub_rows,
                BLOCK_M=block_m,
                C=self.layout.chunk_size,
                COLD_PLANE_BYTES=self.cold_plane_bytes,
                OFF_A0=reg["A0"],
                W_A0=w_a0,
                OFF_A1=reg["A1"],
                W_A1=w_a1,
                OFF_B0=reg["B0"],
                W_B0=w_b0,
                OFF_B1=reg["B1"],
                W_B1=w_b1,
                OFF_SCALE=reg["scale"],
                OFF_MASK=reg["mask"],
                KV_FMT=self.kv_format.name,
                HOT_ELEM=hot_elem,
                num_warps=4,
                num_stages=1,
            )
        else:
            ((w_a0, w_a1),) = self.layout.bit_planes
            _tq_decode_integer_kernel[grid](
                src_t,
                dst_t,
                self._hot_kv_ptrs,
                self._hot_sc_ptrs,
                self._cold_kv_ptrs,
                self._w_dec,
                self._lut,
                self.num_kv_heads,
                D=self.head_dim,
                PAGE_SIZE=self.page_size,
                ROWS=self.layout.rows,
                SUB_ROWS=sub_rows,
                BLOCK_M=block_m,
                C=self.layout.chunk_size,
                COLD_PLANE_BYTES=self.cold_plane_bytes,
                OFF_A0=reg["A0"],
                W_A0=w_a0,
                OFF_A1=reg["A1"],
                W_A1=w_a1,
                OFF_SCALE=reg["scale"],
                KV_FMT=self.kv_format.name,
                HOT_ELEM=hot_elem,
                num_warps=4,
                num_stages=1,
            )

    def to_host(self, src_pages: list[int], dst_host_pages: list[int]) -> None:
        if not src_pages:
            return
        self._maybe_choose_splits(src_pages)
        runs = _coalesce_page_runs(src_pages, dst_host_pages)
        if not self._gpu_codec_ok or self.copy_stream is None:
            self._encode_pages_cpu(src_pages, dst_host_pages)
            for dev_b, host_b in zip(
                self.aux_dev_banks, self.aux_host_banks, strict=True
            ):
                for s0, d0, n in runs:
                    host_b[d0 : d0 + n].copy_(dev_b[s0 : s0 + n].to("cpu"))
            return

        cur = torch.cuda.current_stream(self.device)
        self.copy_stream.wait_stream(cur)
        if self.engine_stream is not None and self.engine_stream != cur:
            self.copy_stream.wait_stream(self.engine_stream)

        with torch.cuda.stream(self.copy_stream):
            self._launch_gpu_encode(src_pages, dst_host_pages)
            for dev_b, host_b in zip(
                self.aux_dev_banks, self.aux_host_banks, strict=True
            ):
                for s0, d0, n in runs:
                    host_b[d0 : d0 + n].copy_(dev_b[s0 : s0 + n], non_blocking=True)
        self.pending_d2h = True

    def from_host(self, src_host_pages: list[int], dst_pages: list[int]) -> None:
        if not src_host_pages:
            return
        if not self._gpu_codec_ok:
            self._decode_pages_cpu(src_host_pages, dst_pages)
            runs = _coalesce_page_runs(src_host_pages, dst_pages)
            for dev_b, host_b in zip(
                self.aux_dev_banks, self.aux_host_banks, strict=True
            ):
                for s0, d0, n in runs:
                    dev_b[d0 : d0 + n].copy_(host_b[s0 : s0 + n].to(dev_b.device))
            return

        self._launch_gpu_decode(src_host_pages, dst_pages)
        if self._aux_multi_h2d_ok:
            from freetoken.kernel.fast_index_copy import fast_index_copy_multi_jit
            from freetoken.kernel.sm_upload import upload_step_tensor

            dst_idx = upload_step_tensor(
                torch.tensor(dst_pages, dtype=torch.int32), self.device
            )
            src_idx = upload_step_tensor(
                torch.tensor(src_host_pages, dtype=torch.int32), self.device
            )
            fast_index_copy_multi_jit(
                self._aux_dev_ptrs,
                self._aux_host_ptrs,
                self._aux_feat_bytes_t,
                dst_idx,
                src_idx,
                blocks_per_bank=self.h2d_blocks,
            )
            return

        runs = _coalesce_page_runs(src_host_pages, dst_pages)
        for dev_b, host_b in zip(self.aux_dev_banks, self.aux_host_banks, strict=True):
            for s0, d0, n in runs:
                dev_b[d0 : d0 + n].copy_(host_b[s0 : s0 + n], non_blocking=True)

    def fence(self) -> None:
        if self.pending_d2h and self.copy_stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self.copy_stream)
            self.pending_d2h = False


__all__ = [
    "TurboQuantLayout",
    "_TurboQuantHostArena",
    "codebook_distortion",
    "haar_rotation",
    "lloyd_max_codebook",
    "turboquant_supported",
]
