#include "core/cuda_allocator.hpp"

#include "core/cuda_check.hpp"

#include <cstdio>
#include <string>

#include <cuda_runtime_api.h>

namespace cookillm {

Result<void*> CudaAllocator::allocate(std::size_t bytes) {
  void* ptr = nullptr;
  // cudaMalloc returns memory aligned to at least 256 bytes, which meets kAllocationAlignment.
  Status status = cuda_status(cudaMalloc(&ptr, bytes), "cudaMalloc", __FILE__, __LINE__);
  if (!status.is_ok()) {
    return status.with_context("allocating " + std::to_string(bytes) + " device bytes");
  }
  return ptr;
}

void CudaAllocator::deallocate(void* ptr) {
  const Status status = cuda_status(cudaFree(ptr), "cudaFree", __FILE__, __LINE__);
  if (!status.is_ok()) {
    std::fprintf(stderr, "cookillm: %s\n", status.to_string().c_str());
  }
}

} // namespace cookillm
