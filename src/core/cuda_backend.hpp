#pragma once

// The backend for one NVIDIA GPU: cudaMalloc memory and one non-blocking stream that all of its
// kernels are queued on.

#include "core/backend.hpp"
#include "core/cuda_allocator.hpp"
#include "core/stream.hpp"

#include <cstddef>
#include <utility>

#include <cuda_runtime_api.h>

namespace cookillm {

// Device limits kernels size their launches by, read once when the backend is created.
struct CudaDeviceProperties {
  int device = 0;
  int compute_capability = 0; // 86 for sm_86
  int multiprocessor_count = 0;
  // Dynamic shared memory one block may use after opting in with cudaFuncSetAttribute.
  int max_shared_memory_per_block_optin = 0;
};

class CudaBackend final : public Backend {
public:
  // Creates the stream on the current CUDA device and reads its properties.
  static Result<CudaBackend> create();

  CudaBackend(CudaBackend&&) = default;
  CudaBackend& operator=(CudaBackend&&) = default;

  Device device() const override { return Device::kCuda; }
  Allocator& allocator() override { return allocator_; }
  Status synchronize() override { return stream_.synchronize(); }

  // Both copies are queued on stream() with cudaMemcpyAsync.
  Status copy_to_device(void* dst, const void* src, std::size_t bytes) override;
  Status copy_to_host(void* dst, const void* src, std::size_t bytes) override;
  Status fill_zero(void* dst, std::size_t bytes) override;

  // Records with CUDA stream capture into an instantiated graph, replayed with cudaGraphLaunch.
  bool can_record() const override { return true; }
  Result<std::unique_ptr<Recording>> record(const std::function<Status()>& enqueue) override;
  Status replay(const Recording& recording) override;

  // The stream this backend's kernels are launched on.
  cudaStream_t stream() const { return stream_.get(); }

  const CudaDeviceProperties& properties() const { return properties_; }

private:
  CudaBackend(Stream stream, CudaDeviceProperties properties)
      : stream_(std::move(stream)), properties_(properties) {}

  CudaAllocator allocator_;
  Stream stream_;
  CudaDeviceProperties properties_;
};

} // namespace cookillm
