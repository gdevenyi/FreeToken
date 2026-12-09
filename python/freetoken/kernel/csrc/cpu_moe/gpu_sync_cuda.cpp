#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <cuda_runtime_api.h>

#include "gpu_sync.h"

namespace freetoken::cpu_moe {
namespace {

// =====================================================================================
// CUDA stream memory operations (driver API, resolved via dlopen -- no link-time or
// toolchain dependence). The GPU side of the flag handshake: submit = WRITE_VALUE
// (done=0 then ready=task word), sync = WAIT_VALUE(done >= 1). The wait is
// executed by the GPU front-end (no SM-resident kernel), so GPU "utilization" stays
// truthful during CPU compute windows -- a resident spin kernel pinned it at 99%,
// which laptop CPU/GPU dynamic power schedulers answered by clamping the CPU's max
// frequency (GEMV workers -1.5x: the reported edge regression). Availability is
// probed functionally at startup (memops_probe); anything unsupported (some driver models,
// vGPU, old drivers) falls back to the cudaLaunchHostFunc path.
#if defined(_WIN32)
static void* cumemop_dlopen() { return (void*)::LoadLibraryA("nvcuda.dll"); }
static void* cumemop_dlsym(void* h, const char* n) {
  return (void*)::GetProcAddress((HMODULE)h, n);
}
#else
static void* cumemop_dlopen() {
  void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
  if (h == nullptr) h = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
  return h;
}
static void* cumemop_dlsym(void* h, const char* n) { return dlsym(h, n); }
#endif

using cuMemOp64_fn = int (*)(void* stream, unsigned long long addr, unsigned long long value,
                             unsigned int flags);
static cuMemOp64_fn g_cu_write64 = nullptr;
static cuMemOp64_fn g_cu_wait64 = nullptr;
static constexpr unsigned int kCuWaitValueGeq = 0x0;   // CU_STREAM_WAIT_VALUE_GEQ
static constexpr unsigned int kCuWriteDefault = 0x0;   // CU_STREAM_WRITE_VALUE_DEFAULT

static bool cumemop_resolve() {
  static bool resolved = [] {
    void* h = cumemop_dlopen();
    if (h == nullptr) return false;
    // 11.7+ made the v2 entry points the default; older drivers export only the v1
    // names with the same signature.
    g_cu_write64 = reinterpret_cast<cuMemOp64_fn>(cumemop_dlsym(h, "cuStreamWriteValue64_v2"));
    if (g_cu_write64 == nullptr)
      g_cu_write64 = reinterpret_cast<cuMemOp64_fn>(cumemop_dlsym(h, "cuStreamWriteValue64"));
    g_cu_wait64 = reinterpret_cast<cuMemOp64_fn>(cumemop_dlsym(h, "cuStreamWaitValue64_v2"));
    if (g_cu_wait64 == nullptr)
      g_cu_wait64 = reinterpret_cast<cuMemOp64_fn>(cumemop_dlsym(h, "cuStreamWaitValue64"));
    return g_cu_write64 != nullptr && g_cu_wait64 != nullptr;
  }();
  return resolved;
}

// GPU side of the flag handshake (see the block comment above): enqueued on the
// caller's (possibly capturing) stream; the WAIT immediate is the constant 1,
// replay-safe under CUDA graphs.
// The startup probe validates EAGER memops; a driver could still reject them at graph
// capture time. Those enqueue errors would otherwise be swallowed here and surface only
// as a later EndCapture failure -- log the first CUresult so triage is one step.
static void cumemop_check(int rc, const char* what) {
  static std::atomic<bool> warned{false};
  if (rc != 0 && !warned.exchange(true)) {
    std::fprintf(stderr,
                 "[freetoken/cpu_moe] %s failed with CUresult=%d (first occurrence; "
                 "subsequent errors are not repeated). If this happened during CUDA "
                 "graph capture, the driver lacks capture support for stream memops -- "
                 "set FREETOKEN_CPU_MOE_FLAG_SYNC=0.\n",
                 what, rc);
  }
}

// =====================================================================================
// libcuda context-rwlock deadlock fix (P0 #11a, magnitude bc216e65d / 83574e2ac):
//
// While the compute stream is parked on cuStreamWaitValue64(done >= 1) during an active
// host-gated decode/graph flight, cuGraphLaunch holds libcuda's context pthread_rwlock
// (rdlock). Calling cudaEventCreate / cudaEventDestroy from another thread (transfer,
// coordinator, or GC) attempts pthread_rwlock_wrlock and deadlocks the process.
//
// Fix:
//   1. Track active host-gated flights in g_active_host_gated_flights.
//   2. Pre-warm a CudaEventPool (disable-timing + blocking-sync pools) outside active
//      flights so hot paths recycle handles without invoking cudaEventCreate/Destroy.
//   3. Defer cudaEventDestroy for overflow handles whenever a host-gated flight is
//      active, draining them safely once flights drop to 0.
//   4. Provide explicit-stream SmallPinnedStaging (<= 64 KiB) backed by a reusable
//      pinned buffer + pooled blocking event so small H2D/D2H transfers never touch
//      legacy stream 0 (cudaMemcpy) and remain visible to non-blocking compute streams.
//
// Controlled by FREETOKEN_CUDA_EVENT_POOL (default 1).

static bool cuda_event_pool_enabled() {
  const char* v = std::getenv("FREETOKEN_CUDA_EVENT_POOL");
  if (v == nullptr || v[0] == '\0') return true;
  return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 ||
           std::strcmp(v, "FALSE") == 0 || std::strcmp(v, "off") == 0 ||
           std::strcmp(v, "OFF") == 0 || std::strcmp(v, "no") == 0 ||
           std::strcmp(v, "NO") == 0);
}

static std::atomic<uint32_t> g_active_host_gated_flights{0};

struct EventPoolStats {
  uint32_t ready_stream = 0;
  uint32_t ready_blocking = 0;
  uint32_t in_flight = 0;
  uint32_t deferred_destroy = 0;
  uint32_t active_flights = 0;
};

class CudaEventPool {
 public:
  static constexpr size_t kPrewarmStreamEvents = 64;
  static constexpr size_t kPrewarmBlockingEvents = 16;
  static constexpr size_t kMaxPooledEvents = 256;

  // Leaky singleton avoids invoking cudaEventDestroy during process exit after
  // CUDA driver teardown.
  static CudaEventPool& instance() {
    static CudaEventPool* pool = new CudaEventPool();
    return *pool;
  }

  void prewarm() {
    if (!cuda_event_pool_enabled()) return;
    if (g_active_host_gated_flights.load(std::memory_order_acquire) > 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    if (prewarmed_) return;
    prewarm_bucket(ready_stream_, kPrewarmStreamEvents, cudaEventDisableTiming);
    prewarm_bucket(ready_blocking_, kPrewarmBlockingEvents,
                   cudaEventBlockingSync | cudaEventDisableTiming);
    prewarmed_ = true;
  }

  cudaEvent_t acquire(bool blocking_sync) {
    const unsigned int flags =
        blocking_sync ? (cudaEventBlockingSync | cudaEventDisableTiming) : cudaEventDisableTiming;
    if (!cuda_event_pool_enabled()) {
      cudaEvent_t ev = nullptr;
      if (cudaEventCreateWithFlags(&ev, flags) != cudaSuccess) return nullptr;
      return ev;
    }

    {
      std::lock_guard<std::mutex> lk(mu_);
      auto& ready = blocking_sync ? ready_blocking_ : ready_stream_;
      if (!ready.empty()) {
        cudaEvent_t ev = ready.back();
        ready.pop_back();
        return ev;
      }
      // Try reclaiming completed in-flight events before creating a new driver handle.
      reclaim_in_flight_locked();
      if (!ready.empty()) {
        cudaEvent_t ev = ready.back();
        ready.pop_back();
        return ev;
      }
    }

    // Never invoke cudaEventCreateWithFlags while a host-gated cuStreamWaitValue64
    // flight holds libcuda's context rwlock (rdlock); caller falls back safely.
    if (g_active_host_gated_flights.load(std::memory_order_acquire) > 0) {
      return nullptr;
    }

    // Fallback creation when no host-gated flight holds libcuda's context rwlock.
    cudaEvent_t ev = nullptr;
    if (cudaEventCreateWithFlags(&ev, flags) != cudaSuccess) {
      (void)cudaGetLastError();
      return nullptr;
    }
    return ev;
  }

  void release(cudaEvent_t ev, bool blocking_sync) {
    if (ev == nullptr) return;
    if (!cuda_event_pool_enabled()) {
      (void)cudaEventDestroy(ev);
      return;
    }

    const cudaError_t q = cudaEventQuery(ev);
    if (q == cudaErrorNotReady) {
      // Clear sticky cudaErrorNotReady so the next runtime check does not observe it.
      (void)cudaGetLastError();
      std::lock_guard<std::mutex> lk(mu_);
      in_flight_.push_back({ev, blocking_sync});
      return;
    }
    if (q != cudaSuccess) {
      (void)cudaGetLastError();
    }

    std::vector<cudaEvent_t> to_destroy;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto& ready = blocking_sync ? ready_blocking_ : ready_stream_;
      if (q == cudaSuccess && ready.size() < kMaxPooledEvents) {
        ready.push_back(ev);
      } else if (g_active_host_gated_flights.load(std::memory_order_acquire) > 0) {
        deferred_destroy_.push_back(ev);
      } else {
        to_destroy.push_back(ev);
        if (!deferred_destroy_.empty()) {
          to_destroy.insert(to_destroy.end(), deferred_destroy_.begin(), deferred_destroy_.end());
          deferred_destroy_.clear();
        }
      }
    }
    for (cudaEvent_t d : to_destroy) {
      (void)cudaEventDestroy(d);
    }
  }

  void drain_deferred_if_safe() {
    if (g_active_host_gated_flights.load(std::memory_order_acquire) > 0) return;
    std::vector<cudaEvent_t> to_destroy;
    {
      std::lock_guard<std::mutex> lk(mu_);
      reclaim_in_flight_locked();
      if (!deferred_destroy_.empty()) {
        to_destroy.swap(deferred_destroy_);
      }
    }
    for (cudaEvent_t d : to_destroy) {
      (void)cudaEventDestroy(d);
    }
  }

  EventPoolStats stats() {
    std::lock_guard<std::mutex> lk(mu_);
    EventPoolStats s;
    s.ready_stream = static_cast<uint32_t>(ready_stream_.size());
    s.ready_blocking = static_cast<uint32_t>(ready_blocking_.size());
    s.in_flight = static_cast<uint32_t>(in_flight_.size());
    s.deferred_destroy = static_cast<uint32_t>(deferred_destroy_.size());
    s.active_flights = g_active_host_gated_flights.load(std::memory_order_acquire);
    return s;
  }

 private:
  struct InFlightEntry {
    cudaEvent_t ev;
    bool blocking_sync;
  };

  void prewarm_bucket(std::vector<cudaEvent_t>& dst, size_t target, unsigned int flags) {
    dst.reserve(target);
    while (dst.size() < target) {
      cudaEvent_t ev = nullptr;
      if (cudaEventCreateWithFlags(&ev, flags) != cudaSuccess) {
        (void)cudaGetLastError();
        break;
      }
      dst.push_back(ev);
    }
  }

  void reclaim_in_flight_locked() {
    if (in_flight_.empty()) return;
    std::vector<InFlightEntry> still_running;
    still_running.reserve(in_flight_.size());
    for (const auto& entry : in_flight_) {
      const cudaError_t q = cudaEventQuery(entry.ev);
      if (q == cudaErrorNotReady) {
        (void)cudaGetLastError();
        still_running.push_back(entry);
        continue;
      }
      if (q != cudaSuccess) {
        (void)cudaGetLastError();
      }
      auto& ready = entry.blocking_sync ? ready_blocking_ : ready_stream_;
      if (q == cudaSuccess && ready.size() < kMaxPooledEvents) {
        ready.push_back(entry.ev);
      } else {
        deferred_destroy_.push_back(entry.ev);
      }
    }
    in_flight_.swap(still_running);
  }

  std::mutex mu_;
  bool prewarmed_ = false;
  std::vector<cudaEvent_t> ready_stream_;
  std::vector<cudaEvent_t> ready_blocking_;
  std::vector<InFlightEntry> in_flight_;
  std::vector<cudaEvent_t> deferred_destroy_;
};

// Reusable double-buffered 64 KiB pinned staging for explicit-stream small H2D/D2H
// transfers (magnitude 83574e2ac BUG-062 fix: eliminates stream-0 cudaMemcpy visibility
// races against CU_STREAM_NON_BLOCKING compute streams).
class SmallPinnedStaging {
 public:
  static constexpr size_t kCapacityBytes = 65536;  // 64 KiB per slot
  static constexpr size_t kNumSlots = 2;

  static SmallPinnedStaging& instance() {
    static SmallPinnedStaging* staging = new SmallPinnedStaging();
    return *staging;
  }

  void prewarm() {
    if (!cuda_event_pool_enabled()) return;
    std::lock_guard<std::mutex> lk(mu_);
    (void)ensure_alloc_locked();
  }

  cudaError_t upload(cudaStream_t stream, void* dst_dev, const void* src_host, size_t nbytes,
                     bool wait_visible) {
    if (nbytes == 0) return cudaSuccess;
    if (dst_dev == nullptr || src_host == nullptr) return cudaErrorInvalidValue;
    if (nbytes > kCapacityBytes) {
      const cudaError_t rc =
          cudaMemcpyAsync(dst_dev, src_host, nbytes, cudaMemcpyHostToDevice, stream);
      if (rc != cudaSuccess || !wait_visible) return rc;
      return sync_stream_with_pooled_event(stream);
    }

    std::lock_guard<std::mutex> lk(mu_);
    const cudaError_t alloc_rc = ensure_alloc_locked();
    if (alloc_rc != cudaSuccess) {
      const cudaError_t rc =
          cudaMemcpyAsync(dst_dev, src_host, nbytes, cudaMemcpyHostToDevice, stream);
      if (rc != cudaSuccess || !wait_visible) return rc;
      return sync_stream_with_pooled_event(stream);
    }

    Slot& slot = slots_[next_slot_];
    next_slot_ = (next_slot_ + 1) % kNumSlots;
    const cudaError_t wait_prev_rc = wait_slot_ready_locked(slot);
    if (wait_prev_rc != cudaSuccess) return wait_prev_rc;

    std::memcpy(slot.buf, src_host, nbytes);
    const cudaError_t copy_rc =
        cudaMemcpyAsync(dst_dev, slot.buf, nbytes, cudaMemcpyHostToDevice, stream);
    if (copy_rc != cudaSuccess) return copy_rc;

    if (wait_visible) {
      return sync_stream_with_pooled_event(stream);
    }
    auto& pool = CudaEventPool::instance();
    cudaEvent_t ev = pool.acquire(/*blocking_sync=*/false);
    if (ev == nullptr) {
      return cudaStreamSynchronize(stream);
    }
    const cudaError_t rec_rc = cudaEventRecord(ev, stream);
    if (rec_rc != cudaSuccess) {
      pool.release(ev, /*blocking_sync=*/false);
      return rec_rc;
    }
    slot.in_flight = ev;
    return cudaSuccess;
  }

  cudaError_t download(cudaStream_t stream, void* dst_host, const void* src_dev, size_t nbytes) {
    if (nbytes == 0) return cudaSuccess;
    if (dst_host == nullptr || src_dev == nullptr) return cudaErrorInvalidValue;
    if (nbytes > kCapacityBytes) {
      const cudaError_t rc =
          cudaMemcpyAsync(dst_host, src_dev, nbytes, cudaMemcpyDeviceToHost, stream);
      if (rc != cudaSuccess) return rc;
      return sync_stream_with_pooled_event(stream);
    }

    std::lock_guard<std::mutex> lk(mu_);
    const cudaError_t alloc_rc = ensure_alloc_locked();
    if (alloc_rc != cudaSuccess) {
      const cudaError_t rc =
          cudaMemcpyAsync(dst_host, src_dev, nbytes, cudaMemcpyDeviceToHost, stream);
      if (rc != cudaSuccess) return rc;
      return sync_stream_with_pooled_event(stream);
    }

    Slot& slot = slots_[next_slot_];
    next_slot_ = (next_slot_ + 1) % kNumSlots;
    const cudaError_t wait_prev_rc = wait_slot_ready_locked(slot);
    if (wait_prev_rc != cudaSuccess) return wait_prev_rc;

    const cudaError_t copy_rc =
        cudaMemcpyAsync(slot.buf, src_dev, nbytes, cudaMemcpyDeviceToHost, stream);
    if (copy_rc != cudaSuccess) return copy_rc;
    const cudaError_t sync_rc = sync_stream_with_pooled_event(stream);
    if (sync_rc != cudaSuccess) return sync_rc;
    std::memcpy(dst_host, slot.buf, nbytes);
    return cudaSuccess;
  }

 private:
  struct Slot {
    void* buf = nullptr;
    cudaEvent_t in_flight = nullptr;
  };

  cudaError_t ensure_alloc_locked() {
    for (size_t i = 0; i < kNumSlots; ++i) {
      if (slots_[i].buf != nullptr) continue;
      if (g_active_host_gated_flights.load(std::memory_order_acquire) > 0) {
        return cudaErrorNotReady;
      }
      const cudaError_t rc =
          cudaHostAlloc(&slots_[i].buf, kCapacityBytes, cudaHostAllocPortable);
      if (rc != cudaSuccess) return rc;
    }
    return cudaSuccess;
  }

  static cudaError_t wait_slot_ready_locked(Slot& slot) {
    if (slot.in_flight == nullptr) return cudaSuccess;
    const cudaError_t rc = cudaEventSynchronize(slot.in_flight);
    CudaEventPool::instance().release(slot.in_flight, /*blocking_sync=*/false);
    slot.in_flight = nullptr;
    return rc;
  }

  static cudaError_t sync_stream_with_pooled_event(cudaStream_t stream) {
    auto& pool = CudaEventPool::instance();
    cudaEvent_t ev = pool.acquire(/*blocking_sync=*/true);
    if (ev == nullptr) {
      return cudaStreamSynchronize(stream);
    }
    cudaError_t rc = cudaEventRecord(ev, stream);
    if (rc == cudaSuccess) {
      rc = cudaEventSynchronize(ev);
    }
    pool.release(ev, /*blocking_sync=*/true);
    return rc;
  }

  std::mutex mu_;
  Slot slots_[kNumSlots];
  size_t next_slot_ = 0;
};

}  // namespace

// ready and done live on separate cache lines of one mapped-pinned block; with UVA the GPU memops and the coordinator use the same addresses.
struct GpuSync::Impl {
  void* block = nullptr;
  void* device_block = nullptr;
  volatile int64_t* ready = nullptr;
  volatile int64_t* done = nullptr;
  std::atomic<bool> in_flight{false};
};

GpuSync::GpuSync(bool require_memops) : impl_(std::make_unique<Impl>()) {
  if (require_memops && !cumemop_resolve())
    throw std::runtime_error("CPU MoE flag sync: CUDA stream memops are unavailable");
  if (cuda_event_pool_enabled()) {
    // Pre-warm pooled events and small pinned staging outside any active host-gated flight.
    CudaEventPool::instance().prewarm();
    SmallPinnedStaging::instance().prewarm();
  }
  const cudaError_t rc =
      cudaHostAlloc(&impl_->block, 128, cudaHostAllocPortable | cudaHostAllocMapped);
  if (rc != cudaSuccess)
    throw std::runtime_error(std::string("CPU MoE flag allocation failed: ") +
                             cudaGetErrorString(rc));
  std::memset(impl_->block, 0, 128);
  impl_->ready = static_cast<volatile int64_t*>(impl_->block);
  impl_->done = impl_->ready + 8;
  const cudaError_t dev_rc = cudaHostGetDevicePointer(&impl_->device_block, impl_->block, 0);
  if (dev_rc != cudaSuccess) {
    cudaFreeHost(impl_->block);
    throw std::runtime_error(std::string("CPU MoE flag device address: ") +
                             cudaGetErrorString(dev_rc));
  }
}

GpuSync::~GpuSync() {
  if (impl_->in_flight.exchange(false, std::memory_order_acq_rel)) {
    g_active_host_gated_flights.fetch_sub(1, std::memory_order_acq_rel);
  }
  CudaEventPool::instance().drain_deferred_if_safe();
  cudaFreeHost(impl_->block);
}

// Functional probe on a scratch pinned int64: enqueue WRITE(7) + WAIT(>=7) + sync.
// Returns true only if the whole memop path works on THIS stream/device/driver.
bool GpuSync::probe(uintptr_t stream) {
  if (!cumemop_resolve()) return false;
  if (cuda_event_pool_enabled()) {
    CudaEventPool::instance().prewarm();
    SmallPinnedStaging::instance().prewarm();
  }
  void* scratch = nullptr;
  if (cudaHostAlloc(&scratch, sizeof(int64_t), cudaHostAllocPortable | cudaHostAllocMapped) !=
      cudaSuccess)
    return false;
  *static_cast<int64_t*>(scratch) = 0;
  auto* s = reinterpret_cast<void*>(stream);
  auto cu_stream = reinterpret_cast<cudaStream_t>(stream);
  const auto addr = reinterpret_cast<unsigned long long>(scratch);
  bool ok = g_cu_write64(s, addr, 7ULL, kCuWriteDefault) == 0 &&
            g_cu_wait64(s, addr, 7ULL, kCuWaitValueGeq) == 0;
  if (ok) {
    auto& pool = CudaEventPool::instance();
    cudaEvent_t ev = pool.acquire(/*blocking_sync=*/true);
    if (ev != nullptr) {
      ok = cudaEventRecord(ev, cu_stream) == cudaSuccess &&
           cudaEventSynchronize(ev) == cudaSuccess;
      pool.release(ev, /*blocking_sync=*/true);
    } else {
      ok = cudaStreamSynchronize(cu_stream) == cudaSuccess;
    }
  }
  // a failed enqueue can leave the WRITE pending on the scratch word
  (void)cudaStreamSynchronize(cu_stream);
  (void)cudaGetLastError();
  cudaFreeHost(scratch);
  return ok;
}

bool GpuSync::host_func_capture_safe() { return true; }

void GpuSync::gpu_submit(uintptr_t stream, uint64_t task) {
  auto* s = reinterpret_cast<void*>(stream);
  // Order matters and is preserved by the front end: reset done BEFORE raising ready,
  // so the coordinator's completion write for THIS step can never be wiped.
  cumemop_check(
      g_cu_write64(s, reinterpret_cast<unsigned long long>(impl_->done), 0ULL, kCuWriteDefault),
      "cuStreamWriteValue64(done)");
  cumemop_check(
      g_cu_write64(s, reinterpret_cast<unsigned long long>(impl_->ready), task, kCuWriteDefault),
      "cuStreamWriteValue64(ready)");
}

void GpuSync::gpu_wait(uintptr_t stream) {
  cumemop_check(g_cu_wait64(reinterpret_cast<void*>(stream),
                            reinterpret_cast<unsigned long long>(impl_->done), 1ULL,
                            kCuWaitValueGeq),
                "cuStreamWaitValue64(done)");
}

uint64_t GpuSync::cpu_poll() {
  // Acquire: everything the GPU made visible before writing ready -- the D2H input copies -- is visible to the worker pool after this read.
  const int64_t task = flag_load_acquire(impl_->ready);
  if (task == 0) return 0;
  if (!impl_->in_flight.exchange(true, std::memory_order_acq_rel)) {
    g_active_host_gated_flights.fetch_add(1, std::memory_order_acq_rel);
  }
  flag_store_release(impl_->ready, 0);  // consume this step's doorbell
  return static_cast<uint64_t>(task);
}

void GpuSync::cpu_done() {
  flag_store_release(impl_->done, 1);
  if (impl_->in_flight.exchange(false, std::memory_order_acq_rel)) {
    const uint32_t prev = g_active_host_gated_flights.fetch_sub(1, std::memory_order_acq_rel);
    if (prev == 1) {
      CudaEventPool::instance().drain_deferred_if_safe();
    }
  }
}

bool GpuSync::pending() const {
  return flag_load_acquire(impl_->ready) != 0 && flag_load_acquire(impl_->done) == 0;
}

uintptr_t GpuSync::ready_word() const { return reinterpret_cast<uintptr_t>(impl_->device_block); }

uintptr_t GpuSync::done_word() const {
  return reinterpret_cast<uintptr_t>(impl_->device_block) + 8 * sizeof(int64_t);
}

}  // namespace freetoken::cpu_moe

// Optional C-ABI entry points for runtime diagnostics and explicit-stream small staging.
extern "C" {

int freetoken_cuda_event_pool_enabled() {
  return freetoken::cpu_moe::cuda_event_pool_enabled() ? 1 : 0;
}

uint32_t freetoken_cuda_active_host_gated_flights() {
  return freetoken::cpu_moe::g_active_host_gated_flights.load(std::memory_order_acquire);
}

void freetoken_cuda_host_gated_flight_begin() {
  freetoken::cpu_moe::g_active_host_gated_flights.fetch_add(1, std::memory_order_acq_rel);
}

void freetoken_cuda_host_gated_flight_end() {
  const uint32_t prev =
      freetoken::cpu_moe::g_active_host_gated_flights.fetch_sub(1, std::memory_order_acq_rel);
  if (prev == 1) {
    freetoken::cpu_moe::CudaEventPool::instance().drain_deferred_if_safe();
  }
}

void* freetoken_cuda_event_pool_acquire(int blocking_sync) {
  return static_cast<void*>(
      freetoken::cpu_moe::CudaEventPool::instance().acquire(blocking_sync != 0));
}

void freetoken_cuda_event_pool_release(void* ev, int blocking_sync) {
  freetoken::cpu_moe::CudaEventPool::instance().release(static_cast<cudaEvent_t>(ev),
                                                        blocking_sync != 0);
}

void freetoken_cuda_event_pool_drain() {
  freetoken::cpu_moe::CudaEventPool::instance().drain_deferred_if_safe();
}

int freetoken_cuda_small_upload(uintptr_t stream, void* dst_dev, const void* src_host,
                                size_t nbytes) {
  return static_cast<int>(freetoken::cpu_moe::SmallPinnedStaging::instance().upload(
      reinterpret_cast<cudaStream_t>(stream), dst_dev, src_host, nbytes,
      /*wait_visible=*/false));
}

int freetoken_cuda_small_download(uintptr_t stream, void* dst_host, const void* src_dev,
                                  size_t nbytes) {
  return static_cast<int>(freetoken::cpu_moe::SmallPinnedStaging::instance().download(
      reinterpret_cast<cudaStream_t>(stream), dst_host, src_dev, nbytes));
}

}  // extern "C"
