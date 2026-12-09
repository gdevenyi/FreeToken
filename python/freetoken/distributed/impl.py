from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from freetoken.kernel import PyNCCLCommunicator


def consistent_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    gemma: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Residual-add + RMSNorm using one identical per-row reduction tree for T=1 and T=3..16.

    Updates ``residual`` in-place with ``x + residual`` and returns ``(norm_out, residual)``.
    On CUDA, dispatches ``freetoken.kernel.triton.norm`` (which pins ``num_warps=8`` across
    all decode and verify shapes ``M < 1024``) when dtypes match; otherwise runs an exact
    row-wise FP32 reference so T=1 decode and T=3..16 verify never switch kernels.
    """
    if x.numel() == 0:
        return torch.empty_like(residual), residual

    if (
        x.is_cuda
        and residual.is_cuda
        and weight.is_cuda
        and x.dtype == residual.dtype == weight.dtype
        and 2 <= x.ndim <= 3
        and x.stride(-1) == 1
        and residual.stride(-1) == 1
    ):
        from freetoken.kernel.triton.norm import (
            fused_add_rmsnorm,
            gemma_fused_add_rmsnorm,
        )

        norm_out = x.clone()
        if gemma:
            gemma_fused_add_rmsnorm(norm_out, residual, weight, eps)
        else:
            fused_add_rmsnorm(norm_out, residual, weight, eps)
        return norm_out, residual

    z = x.float() + residual.float()
    residual.copy_(z.to(residual.dtype))
    inv = torch.rsqrt((z * z).mean(dim=-1, keepdim=True) + eps)
    w = weight.float() + 1.0 if gemma else weight.float()
    norm_out = (z * inv * w).to(residual.dtype)
    return norm_out, residual


@dataclass
class DistributedImpl(ABC):
    @abstractmethod
    def all_reduce(self, x: torch.Tensor) -> torch.Tensor: ...

    @abstractmethod
    def all_gather(self, x: torch.Tensor) -> torch.Tensor: ...

    def all_reduce_fp32_to_dtype(
        self, x: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor:
        """All-reduce FP32 partials with single post-AllReduce rounding when ``FREETOKEN_PCIE_AR_FP32_ACC=1``."""
        if x.numel() == 0:
            return torch.empty(x.shape, dtype=out_dtype, device=x.device)
        if x.dtype == out_dtype:
            return self.all_reduce(x)
        if x.dtype == torch.float32 and out_dtype in (torch.bfloat16, torch.float16):
            from freetoken.kernel.pcie_allreduce import pcie_ar_fp32_acc_enabled

            if pcie_ar_fp32_acc_enabled():
                return self.all_reduce(x).to(out_dtype)
            return self.all_reduce(x.to(out_dtype))
        return self.all_reduce(x).to(out_dtype)

    def all_reduce_add_rmsnorm(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float = 1e-6,
        *,
        gemma: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """All-reduce ``x``, update ``residual += reduced``, and apply consistent RMSNorm."""
        if x.numel() == 0:
            return torch.empty_like(residual), residual
        reduced = (
            self.all_reduce_fp32_to_dtype(x, residual.dtype)
            if x.dtype == torch.float32
            else self.all_reduce(x)
        )
        return consistent_add_rmsnorm(reduced, residual, weight, eps, gemma=gemma)


@dataclass
class TorchDistributedImpl(DistributedImpl):
    group: dist.ProcessGroup | None = None

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        tp_size = dist.get_world_size(self.group)
        if tp_size == 1:
            return x
        dist.all_reduce(x, op=dist.ReduceOp.SUM, group=self.group)
        return x

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        tp_size = dist.get_world_size(self.group)
        if tp_size == 1:
            return x
        shape = list(x.shape)
        shape[0] = shape[0] * tp_size
        out = torch.empty(shape, dtype=x.dtype, device=x.device)
        dist.all_gather_into_tensor(out, x, group=self.group)
        return out


@dataclass
class PyNCCLDistributedImpl(DistributedImpl):
    comm: PyNCCLCommunicator
    size: int | None = None

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        self.comm.all_reduce(x, "sum")
        return x

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        world_size = self.size
        if world_size is None:
            from .info import get_tp_info

            world_size = get_tp_info().size
        output_shape = list(x.shape)
        output_shape[0] *= world_size
        result = x.new_empty(output_shape)
        self.comm.all_gather(result, x)
        return result


@dataclass
class PcieSysmemDistributedImpl(DistributedImpl):
    """Two-tier pinned-sysmem PCIe TP=2 AllReduce with PyNCCL fallback for AllGather / oversized tensors."""

    pcie_comm: Any
    fallback: DistributedImpl
    max_bytes: int

    _SUPPORTED_DTYPES: ClassVar[tuple[torch.dtype, ...]] = (
        torch.bfloat16,
        torch.float16,
        torch.float32,
        torch.int32,
    )

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        if x.numel() == 0:
            return x
        if (
            x.is_cuda
            and x.is_contiguous()
            and x.dtype in self._SUPPORTED_DTYPES
            and x.nbytes <= self.max_bytes
        ):
            if (x.data_ptr() & 15) == 0:
                self.pcie_comm.all_reduce(x.view(-1))
            else:
                staged = x.clone()
                self.pcie_comm.all_reduce(staged.view(-1))
                x.copy_(staged)
            return x
        return self.fallback.all_reduce(x)

    def all_reduce_fp32_to_dtype(
        self, x: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor:
        if x.numel() == 0:
            return torch.empty(x.shape, dtype=out_dtype, device=x.device)
        if x.dtype == out_dtype:
            return self.all_reduce(x)
        if x.dtype == torch.float32 and out_dtype in (torch.bfloat16, torch.float16):
            from freetoken.kernel.pcie_allreduce import pcie_ar_fp32_acc_enabled

            if not pcie_ar_fp32_acc_enabled():
                return self.all_reduce(x.to(out_dtype))
            if (
                x.is_cuda
                and x.is_contiguous()
                and x.nbytes <= self.max_bytes
                and hasattr(self.pcie_comm, "all_reduce_fp32_to_out")
            ):
                src = x if (x.data_ptr() & 15) == 0 else x.clone()
                out = torch.empty(x.shape, dtype=out_dtype, device=x.device)
                self.pcie_comm.all_reduce_fp32_to_out(src.view(-1), out.view(-1))
                return out
            return self.fallback.all_reduce(x).to(out_dtype)
        return super().all_reduce_fp32_to_dtype(x, out_dtype)

    def all_reduce_add_rmsnorm(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float = 1e-6,
        *,
        gemma: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if x.numel() == 0:
            return torch.empty_like(residual), residual

        from freetoken.kernel.pcie_allreduce import (
            pcie_ar_fp32_acc_enabled,
            pcie_ar_fused_norm_enabled,
        )

        if pcie_ar_fused_norm_enabled() and hasattr(
            self.pcie_comm, "all_reduce_add_rmsnorm"
        ):
            in_t = (
                x
                if (x.dtype != torch.float32 or pcie_ar_fp32_acc_enabled())
                else x.to(residual.dtype)
            )
            if (
                in_t.is_cuda
                and residual.is_cuda
                and weight.is_cuda
                and in_t.ndim == 2
                and residual.ndim == 2
                and weight.ndim == 1
                and in_t.shape == residual.shape
                and weight.shape[0] == in_t.shape[1]
                and in_t.is_contiguous()
                and residual.is_contiguous()
                and weight.is_contiguous()
                and residual.dtype in (torch.bfloat16, torch.float16)
                and weight.dtype == residual.dtype
                and in_t.dtype in (residual.dtype, torch.float32)
                and in_t.nbytes <= self.max_bytes
            ):
                norm_out = torch.empty_like(residual)
                self.pcie_comm.all_reduce_add_rmsnorm(
                    in_t, residual, weight, norm_out, float(eps), bool(gemma)
                )
                return norm_out, residual

        reduced = (
            self.all_reduce_fp32_to_dtype(x, residual.dtype)
            if x.dtype == torch.float32
            else self.all_reduce(x)
        )
        return consistent_add_rmsnorm(reduced, residual, weight, eps, gemma=gemma)

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        return self.fallback.all_gather(x)

    def close(self) -> None:
        if self.pcie_comm is not None and hasattr(self.pcie_comm, "close"):
            self.pcie_comm.close()


def create_pynccl_impl(
    rank: int, size: int, tp_cpu_group: torch.distributed.ProcessGroup, max_bytes: int
) -> DistributedImpl:
    """Create a PyNCCL communicator for a group of ``size`` ranks (wrapping with pinned-sysmem PCIe AllReduce for TP=2 when enabled)."""
    from freetoken.kernel import (
        init_pcie_allreduce,
        init_pynccl,
        pcie_allreduce_enabled,
    )

    comm = init_pynccl(
        tp_rank=rank,
        tp_size=size,
        tp_cpu_group=tp_cpu_group,
        max_size_bytes=max_bytes,
    )
    pynccl_impl = PyNCCLDistributedImpl(comm=comm, size=size)
    if size == 2 and pcie_allreduce_enabled():
        pcie_comm = init_pcie_allreduce(
            tp_rank=rank,
            tp_size=size,
            tp_cpu_group=tp_cpu_group,
        )
        if pcie_comm is not None:
            return PcieSysmemDistributedImpl(
                pcie_comm=pcie_comm,
                fallback=pynccl_impl,
                max_bytes=pcie_comm.max_bytes,
            )
    return pynccl_impl
