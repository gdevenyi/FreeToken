# Adapt from https://github.com/fla-org/flash-linear-attention/blob/main/fla/modules/l2norm.py
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang


import torch
import triton
import triton.language as tl
from torch import nn

from freetoken.kernel.fla.utils import (
    autotune_cache_kwargs,
    fla_autotune_sm89_enabled,
    input_guard,
)

# Threshold splitting small-T (warm TTFT / short prompts / decode) from large-T (long prefill).
# Static 2-bucket dispatch guarantees at most 2 compiled binaries per D and ZERO runtime
# autotune benchmark stalls on novel prompt lengths T.
L2NORM_SM89_LARGE_T_THRESHOLD = 2048

# Single-config static wrappers retained for API/test compatibility; runtime dispatch in
# l2norm_fwd() calls l2norm_fwd_kernel / l2norm_fwd_kernel1 directly with zero autotune search.
_L2NORM_AUTOTUNE_CONFIGS = [
    triton.Config({"BT": 16}, num_warps=2, num_stages=2),
]
_L2NORM1_AUTOTUNE_CONFIGS = [
    triton.Config({}, num_warps=4, num_stages=2),
]


def l2norm_t_bucket(T: int) -> int:
    """Coarse 2-bucket length class (0: small T <= 2048, 1: large T > 2048)."""
    return 1 if T > L2NORM_SM89_LARGE_T_THRESHOLD else 0


def select_sm89_l2norm_config(T: int, D: int) -> tuple[int, int, int]:
    """Static pre-tuned SM89 ``(BT, num_warps, num_stages)`` for ``l2norm_fwd_kernel``.

    Verified spill-free via ``ptxas --gpu-name=sm_89`` (48-56 regs/thread):
    - Small ``T <= 2048`` (warm TTFT / short prompts): ``BT=8, nw=1, ns=2`` (0 barriers, high CTA count).
    - Large ``T > 2048`` (long prefill): ``BT=16, nw=2, ns=2`` (48 regs -> 42 warps/SM = 87.5% occupancy).
    """
    bd = triton.next_power_of_2(max(1, D))
    large = l2norm_t_bucket(T) == 1
    if bd <= 128:
        return (16, 2, 2) if large else (8, 1, 2)
    if bd <= 256:
        return (16, 4, 2) if large else (8, 2, 2)
    return (8, 4, 2)


def select_sm89_l2norm1_config(D: int) -> tuple[int, int]:
    """Static pre-tuned SM89 ``(num_warps, num_stages)`` for ``l2norm_fwd_kernel1`` (D > 512)."""
    bd = triton.next_power_of_2(max(1, D))
    return (4 if bd <= 1024 else 8, 2)


@triton.jit
def l2norm_fwd_kernel1(
    x,
    y,
    D,
    BD: tl.constexpr,
    eps,
):
    i_t = tl.program_id(0)
    x += i_t * D
    y += i_t * D
    # Compute mean and variance
    cols = tl.arange(0, BD)
    mask = cols < D
    b_x = tl.load(x + cols, mask=mask, other=0.0).to(tl.float32)
    b_var = tl.sum(b_x * b_x, axis=0)
    b_rstd = 1 / tl.sqrt(b_var + eps)
    # Normalize and apply linear transformation
    b_y = b_x * b_rstd
    tl.store(y + cols, b_y, mask=mask)


@triton.autotune(
    configs=_L2NORM1_AUTOTUNE_CONFIGS,
    key=["D"],
    **autotune_cache_kwargs,
)
@triton.jit
def l2norm_fwd_kernel1_autotuned(
    x,
    y,
    D,
    BD: tl.constexpr,
    eps,
):
    i_t = tl.program_id(0)
    x += i_t * D
    y += i_t * D
    cols = tl.arange(0, BD)
    mask = cols < D
    b_x = tl.load(x + cols, mask=mask, other=0.0).to(tl.float32)
    b_var = tl.sum(b_x * b_x, axis=0)
    b_rstd = 1 / tl.sqrt(b_var + eps)
    b_y = b_x * b_rstd
    tl.store(y + cols, b_y, mask=mask)


@triton.jit(do_not_specialize=["T"])
def l2norm_fwd_kernel(
    x,
    y,
    eps,
    T,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    i_t = tl.program_id(0)
    p_x = tl.make_block_ptr(x, (T, D), (D, 1), (i_t * BT, 0), (BT, BD), (1, 0))
    b_x = tl.load(p_x, boundary_check=(0, 1)).to(tl.float32)
    b_var = tl.sum(b_x * b_x, axis=1)
    b_y = b_x / tl.sqrt(b_var + eps)[:, None]
    p_y = tl.make_block_ptr(y, (T, D), (D, 1), (i_t * BT, 0), (BT, BD), (1, 0))
    tl.store(p_y, b_y.to(p_y.dtype.element_ty), boundary_check=(0, 1))


@triton.autotune(
    configs=_L2NORM_AUTOTUNE_CONFIGS,
    key=["D"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def l2norm_fwd_kernel_autotuned(
    x,
    y,
    eps,
    T,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    i_t = tl.program_id(0)
    p_x = tl.make_block_ptr(x, (T, D), (D, 1), (i_t * BT, 0), (BT, BD), (1, 0))
    b_x = tl.load(p_x, boundary_check=(0, 1)).to(tl.float32)
    b_var = tl.sum(b_x * b_x, axis=1)
    b_y = b_x / tl.sqrt(b_var + eps)[:, None]
    p_y = tl.make_block_ptr(y, (T, D), (D, 1), (i_t * BT, 0), (BT, BD), (1, 0))
    tl.store(p_y, b_y.to(p_y.dtype.element_ty), boundary_check=(0, 1))


def l2norm_fwd(
    x: torch.Tensor, eps: float = 1e-6, output_dtype: torch.dtype | None = None
):
    x_shape_og = x.shape
    x = x.view(-1, x.shape[-1])
    # allocate output
    if output_dtype is None:
        y = torch.empty_like(x)
    else:
        y = torch.empty_like(x, dtype=output_dtype)
    assert y.stride(-1) == 1
    T, D = x.shape[0], x.shape[-1]
    # Less than 64KB per feature: enqueue fused kernel
    MAX_FUSED_SIZE = 65536 // x.element_size()
    BD = min(MAX_FUSED_SIZE, triton.next_power_of_2(D))
    if D > BD:
        raise RuntimeError("This layer doesn't support feature dim >= 64KB.")

    use_sm89 = fla_autotune_sm89_enabled()
    if D <= 512:
        if use_sm89:
            bt, nw, ns = select_sm89_l2norm_config(T, D)
        else:
            bt, nw, ns = 16, 8, 3

        l2norm_fwd_kernel[(triton.cdiv(T, bt),)](
            x,
            y,
            eps,
            T=T,
            D=D,
            BD=BD,
            BT=bt,
            num_warps=nw,
            num_stages=ns,
        )
    else:
        if use_sm89:
            nw, ns = select_sm89_l2norm1_config(D)
        else:
            nw, ns = 8, 3
        l2norm_fwd_kernel1[(T,)](
            x,
            y,
            eps=eps,
            D=D,
            BD=BD,
            num_warps=nw,
            num_stages=ns,
        )

    return y.view(x_shape_og)


class L2NormFunction(torch.autograd.Function):
    @staticmethod
    @input_guard
    def forward(ctx, x, eps=1e-6, output_dtype=None):
        return l2norm_fwd(x, eps, output_dtype)


def l2norm(
    x: torch.Tensor, eps: float = 1e-6, output_dtype: torch.dtype | None = None
) -> torch.Tensor:
    return L2NormFunction.apply(x, eps, output_dtype)


l2_norm = l2norm


class L2Norm(nn.Module):
    def __init__(self, eps: float = 1e-6, output_dtype: torch.dtype | None = None):
        super().__init__()
        self.eps = eps
        self.output_dtype = output_dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return l2norm(x, self.eps, self.output_dtype)
