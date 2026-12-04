#pragma once

// The backend for one NVIDIA GPU: cudaMalloc memory and one non-blocking stream that all of its
// kernels are queued on.

#include "core/backend.hpp"
#include "core/cuda_allocator.hpp"
#include "core/stream.hpp"

#include <utility>

#include <cuda_runtime_api.h>

namespace cookillm {

class CudaBackend final : public Backend {
public:
  // Creates the stream on the current CUDA device.
  static Result<CudaBackend> create();

  CudaBackend(CudaBackend&&) = default;
  CudaBackend& operator=(CudaBackend&&) = default;

  Device device() const override { return Device::kCuda; }
  Allocator& allocator() override { return allocator_; }
  Status synchronize() override { return stream_.synchronize(); }

  // The stream this backend's kernels are launched on.
  cudaStream_t stream() const { return stream_.get(); }

private:
  explicit CudaBackend(Stream stream) : stream_(std::move(stream)) {}

  CudaAllocator allocator_;
  Stream stream_;
};

} // namespace cookillm
