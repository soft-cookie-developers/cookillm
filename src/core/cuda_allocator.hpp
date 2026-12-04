#pragma once

// Device memory from cudaMalloc on the current device.

#include "core/allocator.hpp"

namespace cookillm {

class CudaAllocator final : public Allocator {
public:
  Result<void*> allocate(std::size_t bytes) override;

  // A failing cudaFree is reported on stderr: deallocation has no caller to return an error to,
  // and the usual cause (a sticky error from an earlier kernel) is reported by the next checked
  // call anyway.
  void deallocate(void* ptr) override;

  Device device() const override { return Device::kCuda; }
};

} // namespace cookillm
