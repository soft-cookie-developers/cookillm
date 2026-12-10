#pragma once

// The backend for one NVIDIA GPU: cudaMalloc memory and one non-blocking stream that all of its
// kernels are queued on, with a cuBLAS handle on the same stream.

#include "core/backend.hpp"
#include "core/cublas_handle.hpp"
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
  // Resident CUDA blocks one multiprocessor holds at most.
  int max_blocks_per_multiprocessor = 0;
};

class CudaBackend final : public Backend {
public:
  // Creates the stream and the cuBLAS handle on the current CUDA device and reads its properties.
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
  Status copy_on_device(void* dst, const void* src, std::size_t bytes) override;
  Result<std::optional<std::size_t>> free_memory() override;

  // Records with CUDA stream capture into an instantiated graph, replayed with cudaGraphLaunch.
  bool can_record() const override { return true; }
  Result<std::unique_ptr<Recording>> record(const std::function<Status()>& enqueue) override;
  Status replay(const Recording& recording) override;

  // The stream this backend's kernels are launched on.
  cudaStream_t stream() const { return stream_.get(); }

  // The cuBLAS handle whose work is queued on stream().
  cublasHandle_t cublas() const { return cublas_.get(); }

  const CudaDeviceProperties& properties() const { return properties_; }

private:
  CudaBackend(Stream stream, CublasHandle cublas, CudaDeviceProperties properties)
      : stream_(std::move(stream)), cublas_(std::move(cublas)), properties_(properties) {}

  CudaAllocator allocator_;
  Stream stream_;
  CublasHandle cublas_; // after stream_, so it is destroyed first
  CudaDeviceProperties properties_;
};

} // namespace cookillm
