// Two-tier Pinned-Sysmem TP=2 AllReduce for PCIe PHB/SYS topologies (e.g. 2x RTX 6000 Ada sm_89).
//
// Tier 1 (< 64 KiB, all decode & small-verify shapes):
//   1-barrier in-kernel SM write-back TX (st.global.wb.v4.u32) into double-buffered
//   mapped host staging ([cap_bytes, 2*cap_bytes) and [2*cap_bytes, 3*cap_bytes)),
//   peer-only system-scope release/acquire barrier (st.release.sys.global.u32 /
//   ld.acquire.sys.global.u32), and vectorized FP32/INT32 reduction.
// Tier 2 (64 KiB .. cap_bytes, medium prefill/verify shapes):
//   Copy-Engine async D2H DMA TX (cudaMemcpyAsync into [0, cap_bytes)) + 2-barrier SM RX.
//
// Fully CUDA-Graph capture-safe: monotonic epoch and bank-parity state live in the
// shared mapped Signal structures, with zero host synchronization or dynamic queries.

#include <freetoken/tensor.h>
#include <freetoken/launch.h>
#include <freetoken/utils.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>

#include <cstddef>
#include <cstdint>

namespace {

constexpr int kMaxBlocks = 144;
constexpr int kTp2PcieBlockCap = 16;
constexpr int kRanks = 16;
constexpr size_t kDmaThresholdBytes = 65536;
constexpr size_t kEvenStageEpochSlot = 1;
constexpr size_t kOddStageEpochSlot = 2;
constexpr int kThreadsPerBlock = 512;
constexpr size_t kBytesPerBlock = static_cast<size_t>(kThreadsPerBlock) * 16ULL;

struct Signal {
  alignas(128) uint32_t start[kMaxBlocks][kRanks];
  alignas(128) uint32_t end[kMaxBlocks][kRanks];
  alignas(128) uint32_t flag[kMaxBlocks];
};

static_assert(sizeof(Signal) == 19072, "Signal ABI size mismatch");
static_assert(offsetof(Signal, end) + 128 * kRanks * sizeof(uint32_t) == 17408,
              "Signal::end[128][0] offset mismatch");

__device__ __forceinline__ void st_global_wb_v4(uint4 *addr, uint4 val) {
  asm volatile("st.global.wb.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(addr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w)
               : "memory");
}

__device__ __forceinline__ uint4 ld_global_cv_v4(const uint4 *addr) {
  uint4 val;
  asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
               : "l"(addr)
               : "memory");
  return val;
}

template <typename T>
__device__ __forceinline__ T ld_peer_elem(const T *addr) {
  if constexpr (sizeof(T) == 2) {
    uint16_t raw;
    asm volatile("ld.global.cv.u16 %0, [%1];"
                 : "=h"(raw)
                 : "l"(addr)
                 : "memory");
    return *reinterpret_cast<const T *>(&raw);
  } else {
    uint32_t raw;
    asm volatile("ld.global.cv.u32 %0, [%1];"
                 : "=r"(raw)
                 : "l"(addr)
                 : "memory");
    return *reinterpret_cast<const T *>(&raw);
  }
}

template <typename T>
__device__ __forceinline__ void st_stage_elem(T *addr, T val) {
  if constexpr (sizeof(T) == 2) {
    uint16_t raw = *reinterpret_cast<const uint16_t *>(&val);
    asm volatile("st.global.wb.u16 [%0], %1;"
                 :
                 : "l"(addr), "h"(raw)
                 : "memory");
  } else {
    uint32_t raw = *reinterpret_cast<const uint32_t *>(&val);
    asm volatile("st.global.wb.u32 [%0], %1;"
                 :
                 : "l"(addr), "r"(raw)
                 : "memory");
  }
}

__device__ __forceinline__ void st_flag_release(uint32_t *addr, uint32_t val) {
  asm volatile("st.release.sys.global.u32 [%1], %0;"
               :
               : "r"(val), "l"(addr)
               : "memory");
}

__device__ __forceinline__ uint32_t ld_flag_acquire(uint32_t *addr) {
  uint32_t val;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
               : "=r"(val)
               : "l"(addr)
               : "memory");
  return val;
}

template <typename T>
__device__ __forceinline__ T *stage_epoch_ptr(T *base, const Signal *sig,
                                              bool odd, size_t fallback_elems) {
  const size_t cap_bytes = static_cast<size_t>(sig->end[128][0]) & ~15ULL;
  const size_t min_bytes = fallback_elems * sizeof(T);
  if (cap_bytes >= min_bytes && cap_bytes > 0) {
    const size_t off_bytes =
        cap_bytes * (odd ? kOddStageEpochSlot : kEvenStageEpochSlot);
    return reinterpret_cast<T *>(reinterpret_cast<char *>(base) + off_bytes);
  }
  if (!odd) {
    return base;
  }
  const size_t aligned_min_bytes = (min_bytes + 15ULL) & ~15ULL;
  return reinterpret_cast<T *>(reinterpret_cast<char *>(base) +
                               aligned_min_bytes);
}

__device__ __forceinline__ bool next_comm_bank_odd(Signal *self_sg,
                                                   bool advance_bank) {
  if (!advance_bank) {
    return false;
  }
  uint32_t *bank_flags = &self_sg->end[129][0];
  const uint32_t bp = bank_flags[blockIdx.x] + 1u;
  __syncthreads();
  if (threadIdx.x == 0) {
    bank_flags[blockIdx.x] = bp;
  }
  if (blockIdx.x == 0) {
    for (int b = static_cast<int>(gridDim.x) + static_cast<int>(threadIdx.x);
         b < kMaxBlocks; b += static_cast<int>(blockDim.x)) {
      bank_flags[b] = bp;
    }
  }
  return (bp & 1u) != 0u;
}

__device__ __forceinline__ void barrier_epoch_release(Signal *sig0,
                                                      Signal *sig1,
                                                      Signal *self_sg,
                                                      int rank) {
  __syncthreads();
  const uint32_t epoch = self_sg->flag[blockIdx.x] + 1u;
  if (threadIdx.x == 0) {
    // Write only to peer's Signal struct and poll our own slot written by peer
    // to avoid dirtying the same 128B host cache line from both root complexes.
    Signal *peer_sg = (rank == 0) ? sig1 : sig0;
    uint32_t *peer_counter = &peer_sg->start[blockIdx.x][rank];
    uint32_t *self_counter = &self_sg->start[blockIdx.x][1 - rank];
    st_flag_release(peer_counter, epoch);
    uint32_t spins = 0;
    while (static_cast<int32_t>(ld_flag_acquire(self_counter) - epoch) < 0) {
      if (++spins > 32u) {
        __nanosleep(64);
      }
    }
    self_sg->flag[blockIdx.x] = epoch;
  }
  __syncthreads();
}

__device__ __forceinline__ float block_reduce_sum_f32(float val, float *sm_red) {
  // Fixed 512-thread (16-warp) reduction tree: identical across T=1 and T=3..16.
  constexpr unsigned int kFullMask = 0xffffffffu;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(kFullMask, val, offset);
  }
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  if (lane == 0) {
    sm_red[warp] = val;
  }
  __syncthreads();
  if (warp == 0) {
    float v = (lane < (kThreadsPerBlock / 32)) ? sm_red[lane] : 0.0f;
#pragma unroll
    for (int offset = (kThreadsPerBlock / 64); offset > 0; offset >>= 1) {
      v += __shfl_down_sync(kFullMask, v, offset);
    }
    if (lane == 0) {
      sm_red[0] = v;
    }
  }
  __syncthreads();
  return sm_red[0];
}

template <typename T> struct ElemTraits;

template <> struct ElemTraits<__nv_bfloat16> {
  using Acc = float;
  static constexpr int kVec = 8;
  __device__ __forceinline__ static float to_acc(__nv_bfloat16 v) {
    return __bfloat162float(v);
  }
  __device__ __forceinline__ static __nv_bfloat16 from_acc(float v) {
    return __float2bfloat16(v);
  }
};

template <> struct ElemTraits<__half> {
  using Acc = float;
  static constexpr int kVec = 8;
  __device__ __forceinline__ static float to_acc(__half v) {
    return __half2float(v);
  }
  __device__ __forceinline__ static __half from_acc(float v) {
    return __float2half(v);
  }
};

template <> struct ElemTraits<float> {
  using Acc = float;
  static constexpr int kVec = 4;
  __device__ __forceinline__ static float to_acc(float v) { return v; }
  __device__ __forceinline__ static float from_acc(float v) { return v; }
};

template <> struct ElemTraits<int32_t> {
  using Acc = int32_t;
  static constexpr int kVec = 4;
  __device__ __forceinline__ static int32_t to_acc(int32_t v) { return v; }
  __device__ __forceinline__ static int32_t from_acc(int32_t v) { return v; }
};

template <typename T>
__global__ void __launch_bounds__(kThreadsPerBlock, 1)
    tp2_pcie_all_reduce_kernel(const T *local_in, T *out, T *s0, T *s1,
                               Signal *__restrict__ sig0,
                               Signal *__restrict__ sig1, int rank,
                               size_t num_elems) {
  using Traits = ElemTraits<T>;
  using Acc = typename Traits::Acc;
  constexpr int kVec = Traits::kVec;

  Signal *self_sg = (rank == 0) ? sig0 : sig1;
  const bool dma_tx = (num_elems * sizeof(T)) >= kDmaThresholdBytes;
  const bool odd = next_comm_bank_odd(self_sg, !dma_tx);

  T *s0_buf = dma_tx ? s0 : stage_epoch_ptr(s0, self_sg, odd, num_elems);
  T *s1_buf = dma_tx ? s1 : stage_epoch_ptr(s1, self_sg, odd, num_elems);
  T *my_s = (rank == 0) ? s0_buf : s1_buf;
  const T *peer_s = (rank == 0) ? s1_buf : s0_buf;

  const bool vec_ok =
      ((num_elems & static_cast<size_t>(kVec - 1)) == 0) &&
      (((reinterpret_cast<uintptr_t>(local_in) |
         reinterpret_cast<uintptr_t>(out) | reinterpret_cast<uintptr_t>(my_s) |
         reinterpret_cast<uintptr_t>(peer_s)) &
        15u) == 0);

  const size_t tid =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

  if (!dma_tx) {
    if (vec_ok) {
      const size_t num_vec = num_elems / static_cast<size_t>(kVec);
      const uint4 *local_v = reinterpret_cast<const uint4 *>(local_in);
      uint4 *my_v = reinterpret_cast<uint4 *>(my_s);
      for (size_t i = tid; i < num_vec; i += stride) {
        st_global_wb_v4(my_v + i, local_v[i]);
      }
    } else {
      for (size_t idx = tid; idx < num_elems; idx += stride) {
        st_stage_elem(my_s + idx, local_in[idx]);
      }
    }
  }
  __threadfence_system();

  barrier_epoch_release(sig0, sig1, self_sg, rank);

  if (vec_ok) {
    const size_t num_vec = num_elems / static_cast<size_t>(kVec);
    const uint4 *local_v = reinterpret_cast<const uint4 *>(local_in);
    const uint4 *peer_v = reinterpret_cast<const uint4 *>(peer_s);
    uint4 *out_v = reinterpret_cast<uint4 *>(out);
    for (size_t i = tid; i < num_vec; i += stride) {
      const uint4 lv = local_v[i];
      const uint4 pv = ld_global_cv_v4(peer_v + i);
      const T *lt = reinterpret_cast<const T *>(&lv);
      const T *pt = reinterpret_cast<const T *>(&pv);
      uint4 ov;
      T *ot = reinterpret_cast<T *>(&ov);
#pragma unroll
      for (int d = 0; d < kVec; ++d) {
        const Acc a_loc = Traits::to_acc(lt[d]);
        const Acc a_peer = Traits::to_acc(pt[d]);
        ot[d] = Traits::from_acc((rank == 0) ? (a_loc + a_peer)
                                             : (a_peer + a_loc));
      }
      out_v[i] = ov;
    }
  } else {
    for (size_t idx = tid; idx < num_elems; idx += stride) {
      const Acc a_loc = Traits::to_acc(local_in[idx]);
      const Acc a_peer = Traits::to_acc(ld_peer_elem(peer_s + idx));
      out[idx] = Traits::from_acc((rank == 0) ? (a_loc + a_peer)
                                              : (a_peer + a_loc));
    }
  }

  if (dma_tx) {
    barrier_epoch_release(sig0, sig1, self_sg, rank);
  }
}

// FP32 unrounded accumulation with single post-AllReduce BF16/FP16 rounding
// (P1 #14, magnitude 2e2a9e973): cuts TP=2 KLD drift by avoiding double rounding.
template <typename OutT>
__global__ void __launch_bounds__(kThreadsPerBlock, 1)
    tp2_pcie_all_reduce_f32_to_low_kernel(const float *__restrict__ local_in,
                                          OutT *__restrict__ out, float *s0,
                                          float *s1, Signal *__restrict__ sig0,
                                          Signal *__restrict__ sig1, int rank,
                                          size_t num_elems) {
  using OutTraits = ElemTraits<OutT>;
  static_assert(sizeof(OutT) == 2, "OutT must be 16-bit float");

  Signal *self_sg = (rank == 0) ? sig0 : sig1;
  const bool dma_tx = (num_elems * sizeof(float)) >= kDmaThresholdBytes;
  const bool odd = next_comm_bank_odd(self_sg, !dma_tx);

  float *s0_buf = dma_tx ? s0 : stage_epoch_ptr(s0, self_sg, odd, num_elems);
  float *s1_buf = dma_tx ? s1 : stage_epoch_ptr(s1, self_sg, odd, num_elems);
  float *my_s = (rank == 0) ? s0_buf : s1_buf;
  const float *peer_s = (rank == 0) ? s1_buf : s0_buf;

  const size_t tid =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

  if (!dma_tx) {
    const bool tx_vec_ok =
        ((num_elems & 3ULL) == 0ULL) &&
        (((reinterpret_cast<uintptr_t>(local_in) |
           reinterpret_cast<uintptr_t>(my_s)) &
          15u) == 0u);
    if (tx_vec_ok) {
      const size_t num_vec4 = num_elems >> 2;
      const uint4 *local_v = reinterpret_cast<const uint4 *>(local_in);
      uint4 *my_v = reinterpret_cast<uint4 *>(my_s);
      for (size_t i = tid; i < num_vec4; i += stride) {
        st_global_wb_v4(my_v + i, local_v[i]);
      }
    } else {
      for (size_t idx = tid; idx < num_elems; idx += stride) {
        st_stage_elem(my_s + idx, local_in[idx]);
      }
    }
  }
  __threadfence_system();

  barrier_epoch_release(sig0, sig1, self_sg, rank);

  const bool rx_vec8_ok =
      ((num_elems & 7ULL) == 0ULL) &&
      (((reinterpret_cast<uintptr_t>(local_in) |
         reinterpret_cast<uintptr_t>(out) |
         reinterpret_cast<uintptr_t>(peer_s)) &
        15u) == 0u);
  if (rx_vec8_ok) {
    const size_t num_vec8 = num_elems >> 3;
    const uint4 *local_v = reinterpret_cast<const uint4 *>(local_in);
    const uint4 *peer_v = reinterpret_cast<const uint4 *>(peer_s);
    uint4 *out_v = reinterpret_cast<uint4 *>(out);
    for (size_t i = tid; i < num_vec8; i += stride) {
      const uint4 lv0 = local_v[2 * i];
      const uint4 lv1 = local_v[2 * i + 1];
      const uint4 pv0 = ld_global_cv_v4(peer_v + 2 * i);
      const uint4 pv1 = ld_global_cv_v4(peer_v + 2 * i + 1);
      const float *lf0 = reinterpret_cast<const float *>(&lv0);
      const float *lf1 = reinterpret_cast<const float *>(&lv1);
      const float *pf0 = reinterpret_cast<const float *>(&pv0);
      const float *pf1 = reinterpret_cast<const float *>(&pv1);
      uint4 ov;
      OutT *ot = reinterpret_cast<OutT *>(&ov);
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        const float sum0 = (rank == 0) ? (lf0[d] + pf0[d]) : (pf0[d] + lf0[d]);
        const float sum1 = (rank == 0) ? (lf1[d] + pf1[d]) : (pf1[d] + lf1[d]);
        ot[d] = OutTraits::from_acc(sum0);
        ot[d + 4] = OutTraits::from_acc(sum1);
      }
      out_v[i] = ov;
    }
  } else {
    for (size_t idx = tid; idx < num_elems; idx += stride) {
      const float a_loc = local_in[idx];
      const float a_peer = ld_peer_elem(peer_s + idx);
      out[idx] = OutTraits::from_acc((rank == 0) ? (a_loc + a_peer)
                                                 : (a_peer + a_loc));
    }
  }

  if (dma_tx) {
    barrier_epoch_release(sig0, sig1, self_sg, rank);
  }
}

// Fused TP=2 AllReduce + Residual-Add + RMSNorm (P1 #14, tessera arx.cu:475 /
// project-maya df082887):
//   - Tier 1 (< 64 KiB): 1-barrier SM write-back TX + fused single-pass RX/add/norm.
//   - Tier 2 (>= 64 KiB): DMA TX + 2-barrier fused RX/add/norm using the EXACT SAME
//     fixed 512-thread per-row reduction tree so T=1 decode and T=3..16 verify match
//     bit-for-bit.
//   - Supports both BF16/FP16 inputs and unrounded FP32 partials (InT=float).
template <typename InT, typename OutT, bool GEMMA>
__global__ void __launch_bounds__(kThreadsPerBlock, 1)
    tp2_pcie_all_reduce_add_rmsnorm_kernel(
        const InT *local_in, OutT *__restrict__ residual,
        const OutT *__restrict__ weight, OutT *norm_out, InT *s0, InT *s1,
        Signal *__restrict__ sig0, Signal *__restrict__ sig1, int rank,
        size_t rows, size_t hidden, float eps) {
  using InTraits = ElemTraits<InT>;
  using OutTraits = ElemTraits<OutT>;
  static_assert(sizeof(OutT) == 2, "OutT must be 16-bit float");

  Signal *self_sg = (rank == 0) ? sig0 : sig1;
  const size_t num_elems = rows * hidden;
  const bool dma_tx = (num_elems * sizeof(InT)) >= kDmaThresholdBytes;
  const bool odd = next_comm_bank_odd(self_sg, !dma_tx);

  InT *s0_buf = dma_tx ? s0 : stage_epoch_ptr(s0, self_sg, odd, num_elems);
  InT *s1_buf = dma_tx ? s1 : stage_epoch_ptr(s1, self_sg, odd, num_elems);
  InT *my_s = (rank == 0) ? s0_buf : s1_buf;
  const InT *peer_s = (rank == 0) ? s1_buf : s0_buf;

  if (!dma_tx) {
    const bool tx_vec_ok =
        ((hidden & static_cast<size_t>(InTraits::kVec - 1)) == 0ULL) &&
        (((reinterpret_cast<uintptr_t>(local_in) |
           reinterpret_cast<uintptr_t>(my_s)) &
          15u) == 0u);
    if (tx_vec_ok) {
      const size_t row_vecs = hidden / static_cast<size_t>(InTraits::kVec);
      for (size_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint4 *loc_v =
            reinterpret_cast<const uint4 *>(local_in + row * hidden);
        uint4 *my_v = reinterpret_cast<uint4 *>(my_s + row * hidden);
        for (size_t i = threadIdx.x; i < row_vecs; i += kThreadsPerBlock) {
          st_global_wb_v4(my_v + i, loc_v[i]);
        }
      }
    } else {
      for (size_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const size_t base = row * hidden;
        for (size_t col = threadIdx.x; col < hidden; col += kThreadsPerBlock) {
          st_stage_elem(my_s + base + col, local_in[base + col]);
        }
      }
    }
  }
  __threadfence_system();

  barrier_epoch_release(sig0, sig1, self_sg, rank);

  __shared__ float sm_red[kThreadsPerBlock / 32];
  const float inv_hidden = 1.0f / static_cast<float>(hidden);
  const bool vec8_ok =
      ((hidden & 7ULL) == 0ULL) &&
      (((reinterpret_cast<uintptr_t>(local_in) |
         reinterpret_cast<uintptr_t>(residual) |
         reinterpret_cast<uintptr_t>(weight) |
         reinterpret_cast<uintptr_t>(norm_out) |
         reinterpret_cast<uintptr_t>(peer_s)) &
        15u) == 0u);

  constexpr int kMaxVecIters = 2;  // 2 * 512 * 8 = 8192 hidden dim in registers
  constexpr int kMaxScalarIters = 16;  // 16 * 512 = 8192 hidden dim in registers

  for (size_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const size_t base = row * hidden;
    const InT *row_loc = local_in + base;
    const InT *row_peer = peer_s + base;
    OutT *row_res = residual + base;
    OutT *row_out = norm_out + base;

    if (vec8_ok && hidden <= static_cast<size_t>(kMaxVecIters * kThreadsPerBlock * 8)) {
      const size_t row_vec8 = hidden >> 3;
      const uint4 *loc_v = reinterpret_cast<const uint4 *>(row_loc);
      const uint4 *peer_v = reinterpret_cast<const uint4 *>(row_peer);
      uint4 *res_v = reinterpret_cast<uint4 *>(row_res);
      const uint4 *w_v = reinterpret_cast<const uint4 *>(weight);
      uint4 *out_v = reinterpret_cast<uint4 *>(row_out);

      float z_cache[kMaxVecIters][8];
      float sq = 0.0f;

#pragma unroll
      for (int iter = 0; iter < kMaxVecIters; ++iter) {
        const size_t v_idx =
            static_cast<size_t>(iter) * kThreadsPerBlock + threadIdx.x;
        if (v_idx < row_vec8) {
          const uint4 rv = res_v[v_idx];
          const OutT *rt = reinterpret_cast<const OutT *>(&rv);
          uint4 new_rv;
          OutT *nrt = reinterpret_cast<OutT *>(&new_rv);

          if constexpr (sizeof(InT) == 4) {
            const uint4 lv0 = loc_v[2 * v_idx];
            const uint4 lv1 = loc_v[2 * v_idx + 1];
            const uint4 pv0 = ld_global_cv_v4(peer_v + 2 * v_idx);
            const uint4 pv1 = ld_global_cv_v4(peer_v + 2 * v_idx + 1);
            const float *lf0 = reinterpret_cast<const float *>(&lv0);
            const float *lf1 = reinterpret_cast<const float *>(&lv1);
            const float *pf0 = reinterpret_cast<const float *>(&pv0);
            const float *pf1 = reinterpret_cast<const float *>(&pv1);
#pragma unroll
            for (int d = 0; d < 4; ++d) {
              const float ar0 =
                  (rank == 0) ? (lf0[d] + pf0[d]) : (pf0[d] + lf0[d]);
              const float ar1 =
                  (rank == 0) ? (lf1[d] + pf1[d]) : (pf1[d] + lf1[d]);
              const float z0 = ar0 + OutTraits::to_acc(rt[d]);
              const float z1 = ar1 + OutTraits::to_acc(rt[d + 4]);
              z_cache[iter][d] = z0;
              z_cache[iter][d + 4] = z1;
              nrt[d] = OutTraits::from_acc(z0);
              nrt[d + 4] = OutTraits::from_acc(z1);
              sq += z0 * z0 + z1 * z1;
            }
          } else {
            const uint4 lv = loc_v[v_idx];
            const uint4 pv = ld_global_cv_v4(peer_v + v_idx);
            const InT *lt = reinterpret_cast<const InT *>(&lv);
            const InT *pt = reinterpret_cast<const InT *>(&pv);
#pragma unroll
            for (int d = 0; d < 8; ++d) {
              const float a_loc = InTraits::to_acc(lt[d]);
              const float a_peer = InTraits::to_acc(pt[d]);
              const float ar = (rank == 0) ? (a_loc + a_peer) : (a_peer + a_loc);
              const float z = ar + OutTraits::to_acc(rt[d]);
              z_cache[iter][d] = z;
              nrt[d] = OutTraits::from_acc(z);
              sq += z * z;
            }
          }
          res_v[v_idx] = new_rv;
        }
      }

      const float inv = rsqrtf(block_reduce_sum_f32(sq, sm_red) * inv_hidden + eps);

#pragma unroll
      for (int iter = 0; iter < kMaxVecIters; ++iter) {
        const size_t v_idx =
            static_cast<size_t>(iter) * kThreadsPerBlock + threadIdx.x;
        if (v_idx < row_vec8) {
          const uint4 wv = w_v[v_idx];
          const OutT *wt = reinterpret_cast<const OutT *>(&wv);
          uint4 ov;
          OutT *ot = reinterpret_cast<OutT *>(&ov);
#pragma unroll
          for (int d = 0; d < 8; ++d) {
            float w = OutTraits::to_acc(wt[d]);
            if constexpr (GEMMA) {
              w += 1.0f;
            }
            ot[d] = OutTraits::from_acc(z_cache[iter][d] * inv * w);
          }
          out_v[v_idx] = ov;
        }
      }
    } else if (hidden <= static_cast<size_t>(kMaxScalarIters * kThreadsPerBlock)) {
      float z_cache[kMaxScalarIters];
      float sq = 0.0f;
#pragma unroll
      for (int iter = 0; iter < kMaxScalarIters; ++iter) {
        const size_t col =
            static_cast<size_t>(iter) * kThreadsPerBlock + threadIdx.x;
        if (col < hidden) {
          const float a_loc = InTraits::to_acc(row_loc[col]);
          const float a_peer = InTraits::to_acc(ld_peer_elem(row_peer + col));
          const float ar = (rank == 0) ? (a_loc + a_peer) : (a_peer + a_loc);
          const float z = ar + OutTraits::to_acc(row_res[col]);
          z_cache[iter] = z;
          row_res[col] = OutTraits::from_acc(z);
          sq += z * z;
        }
      }

      const float inv = rsqrtf(block_reduce_sum_f32(sq, sm_red) * inv_hidden + eps);

#pragma unroll
      for (int iter = 0; iter < kMaxScalarIters; ++iter) {
        const size_t col =
            static_cast<size_t>(iter) * kThreadsPerBlock + threadIdx.x;
        if (col < hidden) {
          float w = OutTraits::to_acc(weight[col]);
          if constexpr (GEMMA) {
            w += 1.0f;
          }
          row_out[col] = OutTraits::from_acc(z_cache[iter] * inv * w);
        }
      }
    } else {
      // Wide hidden dim (> 8192): pass 1 writes updated residual once (never re-reads PCIe peer).
      float sq = 0.0f;
      for (size_t col = threadIdx.x; col < hidden; col += kThreadsPerBlock) {
        const float a_loc = InTraits::to_acc(row_loc[col]);
        const float a_peer = InTraits::to_acc(ld_peer_elem(row_peer + col));
        const float ar = (rank == 0) ? (a_loc + a_peer) : (a_peer + a_loc);
        const float z = ar + OutTraits::to_acc(row_res[col]);
        row_res[col] = OutTraits::from_acc(z);
        sq += z * z;
      }

      const float inv = rsqrtf(block_reduce_sum_f32(sq, sm_red) * inv_hidden + eps);

      for (size_t col = threadIdx.x; col < hidden; col += kThreadsPerBlock) {
        const float z = OutTraits::to_acc(row_res[col]);
        float w = OutTraits::to_acc(weight[col]);
        if constexpr (GEMMA) {
          w += 1.0f;
        }
        row_out[col] = OutTraits::from_acc(z * inv * w);
      }
    }
  }

  if (dma_tx) {
    barrier_epoch_release(sig0, sig1, self_sg, rank);
  }
}

struct PcieAllReduceWrapper : public tvm::ffi::Object {
public:
  PcieAllReduceWrapper(int rank, int64_t sig0_ptr, int64_t sig1_ptr,
                       int64_t stage0_ptr, int64_t stage1_ptr,
                       int64_t cap_bytes, int block_cap)
      : m_rank(rank),
        m_sig0(reinterpret_cast<Signal *>(static_cast<uintptr_t>(sig0_ptr))),
        m_sig1(reinterpret_cast<Signal *>(static_cast<uintptr_t>(sig1_ptr))),
        m_stage0(reinterpret_cast<void *>(static_cast<uintptr_t>(stage0_ptr))),
        m_stage1(reinterpret_cast<void *>(static_cast<uintptr_t>(stage1_ptr))),
        m_cap_bytes(static_cast<size_t>(cap_bytes)),
        m_block_cap(block_cap < 1
                        ? 1
                        : (block_cap > kTp2PcieBlockCap ? kTp2PcieBlockCap
                                                        : block_cap)) {
    host::RuntimeCheck(rank == 0 || rank == 1,
                       "PcieAllReduceWrapper requires TP=2 rank in {0, 1}");
    host::RuntimeCheck(m_sig0 != nullptr && m_sig1 != nullptr &&
                           m_stage0 != nullptr && m_stage1 != nullptr,
                       "PcieAllReduceWrapper pointers must be non-null");
    host::RuntimeCheck(m_cap_bytes >= kDmaThresholdBytes &&
                           (m_cap_bytes & 15ULL) == 0,
                       "PcieAllReduceWrapper cap_bytes must be >= 64 KiB and "
                       "16-byte aligned");
  }

  auto all_reduce(tvm::ffi::TensorView t) const -> void {
    using namespace host;
    RuntimeCheck(t.device().device_type == kDLCUDA,
                 "Tensor must be on CUDA device");
    RuntimeCheck(t.is_contiguous(), "Tensor must be contiguous");
    const auto num_elems = static_cast<size_t>(t.shape().Product());
    if (num_elems == 0) {
      return;
    }
    const auto dtype = t.dtype();
    RuntimeCheck(dtype.lanes == 1, "Vector lanes != 1 unsupported");
    const size_t elem_bytes = static_cast<size_t>(dtype.bits / 8);
    const size_t size_bytes = num_elems * elem_bytes;
    RuntimeCheck(size_bytes <= m_cap_bytes,
                 "Tensor exceeds PcieAllReduceWrapper staging capacity");

    void *data_ptr = t.data_ptr();
    const auto stream = LaunchKernel::resolve_device(t.device());

    if (size_bytes >= kDmaThresholdBytes) {
      void *my_stage = (m_rank == 0) ? m_stage0 : m_stage1;
      CUDA_CHECK(::cudaMemcpyAsync(my_stage, data_ptr, size_bytes,
                                   ::cudaMemcpyDefault, stream));
    }

    size_t raw_blocks = (size_bytes + kBytesPerBlock - 1ULL) / kBytesPerBlock;
    if (raw_blocks < 1ULL) {
      raw_blocks = 1ULL;
    }
    if (raw_blocks > static_cast<size_t>(m_block_cap)) {
      raw_blocks = static_cast<size_t>(m_block_cap);
    }
    const dim3 grid(static_cast<unsigned int>(raw_blocks));
    const dim3 block(static_cast<unsigned int>(kThreadsPerBlock));

    if (dtype.code == DLDataTypeCode::kDLBfloat && dtype.bits == 16) {
      tp2_pcie_all_reduce_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
          static_cast<const __nv_bfloat16 *>(data_ptr),
          static_cast<__nv_bfloat16 *>(data_ptr),
          static_cast<__nv_bfloat16 *>(m_stage0),
          static_cast<__nv_bfloat16 *>(m_stage1), m_sig0, m_sig1, m_rank,
          num_elems);
    } else if (dtype.code == DLDataTypeCode::kDLFloat && dtype.bits == 16) {
      tp2_pcie_all_reduce_kernel<__half><<<grid, block, 0, stream>>>(
          static_cast<const __half *>(data_ptr),
          static_cast<__half *>(data_ptr), static_cast<__half *>(m_stage0),
          static_cast<__half *>(m_stage1), m_sig0, m_sig1, m_rank, num_elems);
    } else if (dtype.code == DLDataTypeCode::kDLFloat && dtype.bits == 32) {
      tp2_pcie_all_reduce_kernel<float><<<grid, block, 0, stream>>>(
          static_cast<const float *>(data_ptr), static_cast<float *>(data_ptr),
          static_cast<float *>(m_stage0), static_cast<float *>(m_stage1),
          m_sig0, m_sig1, m_rank, num_elems);
    } else if (dtype.code == DLDataTypeCode::kDLInt && dtype.bits == 32) {
      tp2_pcie_all_reduce_kernel<int32_t><<<grid, block, 0, stream>>>(
          static_cast<const int32_t *>(data_ptr),
          static_cast<int32_t *>(data_ptr), static_cast<int32_t *>(m_stage0),
          static_cast<int32_t *>(m_stage1), m_sig0, m_sig1, m_rank, num_elems);
    } else {
      RuntimeCheck(false, "Unsupported dtype for PcieAllReduceWrapper");
    }
    CUDA_CHECK(::cudaGetLastError());
  }

  auto all_reduce_fp32_to_out(tvm::ffi::TensorView in_f32,
                              tvm::ffi::TensorView out_low) const -> void {
    using namespace host;
    RuntimeCheck(in_f32.device().device_type == kDLCUDA &&
                     out_low.device().device_type == kDLCUDA,
                 "Tensors must be on CUDA device");
    RuntimeCheck(in_f32.is_contiguous() && out_low.is_contiguous(),
                 "Tensors must be contiguous");
    const auto num_elems = static_cast<size_t>(in_f32.shape().Product());
    RuntimeCheck(num_elems == static_cast<size_t>(out_low.shape().Product()),
                 "in_f32 and out_low must have identical element counts");
    if (num_elems == 0) {
      return;
    }
    const auto in_dtype = in_f32.dtype();
    const auto out_dtype = out_low.dtype();
    RuntimeCheck(in_dtype.lanes == 1 && out_dtype.lanes == 1,
                 "Vector lanes != 1 unsupported");
    RuntimeCheck(in_dtype.code == DLDataTypeCode::kDLFloat &&
                     in_dtype.bits == 32,
                 "all_reduce_fp32_to_out requires float32 input");
    const size_t size_bytes = num_elems * sizeof(float);
    RuntimeCheck(size_bytes <= m_cap_bytes,
                 "Tensor exceeds PcieAllReduceWrapper staging capacity");

    const auto stream = LaunchKernel::resolve_device(in_f32.device());
    if (size_bytes >= kDmaThresholdBytes) {
      void *my_stage = (m_rank == 0) ? m_stage0 : m_stage1;
      CUDA_CHECK(::cudaMemcpyAsync(my_stage, in_f32.data_ptr(), size_bytes,
                                   ::cudaMemcpyDefault, stream));
    }

    size_t raw_blocks = (size_bytes + kBytesPerBlock - 1ULL) / kBytesPerBlock;
    if (raw_blocks < 1ULL) {
      raw_blocks = 1ULL;
    }
    if (raw_blocks > static_cast<size_t>(m_block_cap)) {
      raw_blocks = static_cast<size_t>(m_block_cap);
    }
    const dim3 grid(static_cast<unsigned int>(raw_blocks));
    const dim3 block(static_cast<unsigned int>(kThreadsPerBlock));

    if (out_dtype.code == DLDataTypeCode::kDLBfloat && out_dtype.bits == 16) {
      tp2_pcie_all_reduce_f32_to_low_kernel<__nv_bfloat16>
          <<<grid, block, 0, stream>>>(
              static_cast<const float *>(in_f32.data_ptr()),
              static_cast<__nv_bfloat16 *>(out_low.data_ptr()),
              static_cast<float *>(m_stage0), static_cast<float *>(m_stage1),
              m_sig0, m_sig1, m_rank, num_elems);
    } else if (out_dtype.code == DLDataTypeCode::kDLFloat &&
               out_dtype.bits == 16) {
      tp2_pcie_all_reduce_f32_to_low_kernel<__half><<<grid, block, 0, stream>>>(
          static_cast<const float *>(in_f32.data_ptr()),
          static_cast<__half *>(out_low.data_ptr()),
          static_cast<float *>(m_stage0), static_cast<float *>(m_stage1),
          m_sig0, m_sig1, m_rank, num_elems);
    } else {
      RuntimeCheck(false,
                   "all_reduce_fp32_to_out supports bfloat16 or float16 output");
    }
    CUDA_CHECK(::cudaGetLastError());
  }

  auto all_reduce_add_rmsnorm(tvm::ffi::TensorView x,
                              tvm::ffi::TensorView residual,
                              tvm::ffi::TensorView weight,
                              tvm::ffi::TensorView norm_out, double eps,
                              bool gemma) const -> void {
    using namespace host;
    RuntimeCheck(x.device().device_type == kDLCUDA &&
                     residual.device().device_type == kDLCUDA &&
                     weight.device().device_type == kDLCUDA &&
                     norm_out.device().device_type == kDLCUDA,
                 "All tensors must be on CUDA device");
    RuntimeCheck(x.is_contiguous() && residual.is_contiguous() &&
                     weight.is_contiguous() && norm_out.is_contiguous(),
                 "All tensors must be contiguous");
    RuntimeCheck(x.ndim() == 2 && residual.ndim() == 2 &&
                     norm_out.ndim() == 2 && weight.ndim() == 1,
                 "Expected 2D x/residual/norm_out and 1D weight");
    const auto rows = static_cast<size_t>(x.size(0));
    const auto hidden = static_cast<size_t>(x.size(1));
    RuntimeCheck(static_cast<size_t>(residual.size(0)) == rows &&
                     static_cast<size_t>(residual.size(1)) == hidden &&
                     static_cast<size_t>(norm_out.size(0)) == rows &&
                     static_cast<size_t>(norm_out.size(1)) == hidden &&
                     static_cast<size_t>(weight.size(0)) == hidden,
                 "Shape mismatch in all_reduce_add_rmsnorm");
    if (rows == 0 || hidden == 0) {
      return;
    }
    RuntimeCheck(residual.data_ptr() != norm_out.data_ptr(),
                 "residual and norm_out must not alias");

    const auto in_dtype = x.dtype();
    const auto out_dtype = norm_out.dtype();
    const auto res_dtype = residual.dtype();
    const auto w_dtype = weight.dtype();
    RuntimeCheck(in_dtype.lanes == 1 && out_dtype.lanes == 1 &&
                     res_dtype.lanes == 1 && w_dtype.lanes == 1,
                 "Vector lanes != 1 unsupported");
    RuntimeCheck(res_dtype.code == out_dtype.code &&
                     res_dtype.bits == out_dtype.bits &&
                     w_dtype.code == out_dtype.code &&
                     w_dtype.bits == out_dtype.bits,
                 "residual, weight, and norm_out dtypes must match");

    const size_t in_elem_bytes = static_cast<size_t>(in_dtype.bits / 8);
    const size_t size_bytes = rows * hidden * in_elem_bytes;
    RuntimeCheck(size_bytes <= m_cap_bytes,
                 "Tensor exceeds PcieAllReduceWrapper staging capacity");

    const auto stream = LaunchKernel::resolve_device(x.device());
    if (size_bytes >= kDmaThresholdBytes) {
      void *my_stage = (m_rank == 0) ? m_stage0 : m_stage1;
      CUDA_CHECK(::cudaMemcpyAsync(my_stage, x.data_ptr(), size_bytes,
                                   ::cudaMemcpyDefault, stream));
    }

    size_t raw_blocks = rows;
    if (raw_blocks > static_cast<size_t>(m_block_cap)) {
      raw_blocks = static_cast<size_t>(m_block_cap);
    }
    const dim3 grid(static_cast<unsigned int>(raw_blocks));
    const dim3 block(static_cast<unsigned int>(kThreadsPerBlock));
    const float eps_f = static_cast<float>(eps);

    const bool out_bf16 =
        (out_dtype.code == DLDataTypeCode::kDLBfloat && out_dtype.bits == 16);
    const bool out_fp16 =
        (out_dtype.code == DLDataTypeCode::kDLFloat && out_dtype.bits == 16);
    const bool in_f32 =
        (in_dtype.code == DLDataTypeCode::kDLFloat && in_dtype.bits == 32);
    const bool in_same =
        (in_dtype.code == out_dtype.code && in_dtype.bits == out_dtype.bits);

    if (out_bf16 && in_same) {
      if (gemma) {
        launch_add_rmsnorm<__nv_bfloat16, __nv_bfloat16, true>(
            x, residual, weight, norm_out, rows, hidden, eps_f, grid, block,
            stream);
      } else {
        launch_add_rmsnorm<__nv_bfloat16, __nv_bfloat16, false>(
            x, residual, weight, norm_out, rows, hidden, eps_f, grid, block,
            stream);
      }
    } else if (out_bf16 && in_f32) {
      if (gemma) {
        launch_add_rmsnorm<float, __nv_bfloat16, true>(
            x, residual, weight, norm_out, rows, hidden, eps_f, grid, block,
            stream);
      } else {
        launch_add_rmsnorm<float, __nv_bfloat16, false>(
            x, residual, weight, norm_out, rows, hidden, eps_f, grid, block,
            stream);
      }
    } else if (out_fp16 && in_same) {
      if (gemma) {
        launch_add_rmsnorm<__half, __half, true>(
            x, residual, weight, norm_out, rows, hidden, eps_f, grid, block,
            stream);
      } else {
        launch_add_rmsnorm<__half, __half, false>(
            x, residual, weight, norm_out, rows, hidden, eps_f, grid, block,
            stream);
      }
    } else if (out_fp16 && in_f32) {
      if (gemma) {
        launch_add_rmsnorm<float, __half, true>(
            x, residual, weight, norm_out, rows, hidden, eps_f, grid, block,
            stream);
      } else {
        launch_add_rmsnorm<float, __half, false>(
            x, residual, weight, norm_out, rows, hidden, eps_f, grid, block,
            stream);
      }
    } else {
      RuntimeCheck(false,
                   "Unsupported (in_dtype, out_dtype) for all_reduce_add_rmsnorm");
    }
    CUDA_CHECK(::cudaGetLastError());
  }

  auto max_bytes() const -> int64_t {
    return static_cast<int64_t>(m_cap_bytes);
  }

  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("freetoken.PcieAllReduceWrapper",
                                    PcieAllReduceWrapper, tvm::ffi::Object);

private:
  template <typename InT, typename OutT, bool GEMMA>
  auto launch_add_rmsnorm(tvm::ffi::TensorView x, tvm::ffi::TensorView residual,
                          tvm::ffi::TensorView weight,
                          tvm::ffi::TensorView norm_out, size_t rows,
                          size_t hidden, float eps_f, dim3 grid, dim3 block,
                          cudaStream_t stream) const -> void {
    tp2_pcie_all_reduce_add_rmsnorm_kernel<InT, OutT, GEMMA>
        <<<grid, block, 0, stream>>>(
            static_cast<const InT *>(x.data_ptr()),
            static_cast<OutT *>(residual.data_ptr()),
            static_cast<const OutT *>(weight.data_ptr()),
            static_cast<OutT *>(norm_out.data_ptr()),
            static_cast<InT *>(m_stage0), static_cast<InT *>(m_stage1), m_sig0,
            m_sig1, m_rank, rows, hidden, eps_f);
  }

  int m_rank;
  Signal *m_sig0;
  Signal *m_sig1;
  void *m_stage0;
  void *m_stage1;
  size_t m_cap_bytes;
  int m_block_cap;
};

auto pcie_signal_bytes() -> int64_t {
  return static_cast<int64_t>(sizeof(Signal));
}

auto pcie_warmup_kernels() -> void {
  cudaFuncAttributes attr{};
  host::CUDA_CHECK(::cudaFuncGetAttributes(
      &attr, tp2_pcie_all_reduce_kernel<__nv_bfloat16>));
  host::CUDA_CHECK(
      ::cudaFuncGetAttributes(&attr, tp2_pcie_all_reduce_kernel<__half>));
  host::CUDA_CHECK(
      ::cudaFuncGetAttributes(&attr, tp2_pcie_all_reduce_kernel<float>));
  host::CUDA_CHECK(
      ::cudaFuncGetAttributes(&attr, tp2_pcie_all_reduce_kernel<int32_t>));
  host::CUDA_CHECK(::cudaFuncGetAttributes(
      &attr, tp2_pcie_all_reduce_f32_to_low_kernel<__nv_bfloat16>));
  host::CUDA_CHECK(::cudaFuncGetAttributes(
      &attr, tp2_pcie_all_reduce_f32_to_low_kernel<__half>));
  host::CUDA_CHECK(::cudaFuncGetAttributes(
      &attr,
      tp2_pcie_all_reduce_add_rmsnorm_kernel<__nv_bfloat16, __nv_bfloat16,
                                             false>));
  host::CUDA_CHECK(::cudaFuncGetAttributes(
      &attr,
      tp2_pcie_all_reduce_add_rmsnorm_kernel<__nv_bfloat16, __nv_bfloat16,
                                             true>));
  host::CUDA_CHECK(::cudaFuncGetAttributes(
      &attr,
      tp2_pcie_all_reduce_add_rmsnorm_kernel<float, __nv_bfloat16, false>));
  host::CUDA_CHECK(::cudaFuncGetAttributes(
      &attr,
      tp2_pcie_all_reduce_add_rmsnorm_kernel<float, __nv_bfloat16, true>));
  host::CUDA_CHECK(::cudaFuncGetAttributes(
      &attr, tp2_pcie_all_reduce_add_rmsnorm_kernel<__half, __half, false>));
  host::CUDA_CHECK(::cudaFuncGetAttributes(
      &attr, tp2_pcie_all_reduce_add_rmsnorm_kernel<__half, __half, true>));
  host::CUDA_CHECK(::cudaFuncGetAttributes(
      &attr, tp2_pcie_all_reduce_add_rmsnorm_kernel<float, __half, false>));
  host::CUDA_CHECK(::cudaFuncGetAttributes(
      &attr, tp2_pcie_all_reduce_add_rmsnorm_kernel<float, __half, true>));
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::ObjectDef<PcieAllReduceWrapper>()
      .def(refl::init<int, int64_t, int64_t, int64_t, int64_t, int64_t, int>(),
           "__init__")
      .def("all_reduce", &PcieAllReduceWrapper::all_reduce)
      .def("all_reduce_fp32_to_out",
           &PcieAllReduceWrapper::all_reduce_fp32_to_out)
      .def("all_reduce_add_rmsnorm",
           &PcieAllReduceWrapper::all_reduce_add_rmsnorm)
      .def("max_bytes", &PcieAllReduceWrapper::max_bytes);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(pcie_signal_bytes, &pcie_signal_bytes);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pcie_warmup_kernels, &pcie_warmup_kernels);

} // namespace
