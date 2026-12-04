#pragma once

// Where raw memory comes from. DeviceBuffer and DeviceArena take an Allocator so their bookkeeping
// can be tested on the host without a GPU.

#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstddef>

namespace cookillm {

class Allocator {
public:
  virtual ~Allocator() = default;

  // Returns at least `bytes` bytes aligned to at least 256 bytes, or a non-ok Status.
  // `bytes` is never zero.
  virtual Result<void*> allocate(std::size_t bytes) = 0;

  // Frees memory returned by allocate(). `ptr` is never null.
  virtual void deallocate(void* ptr) = 0;

  // The memory space allocate() returns.
  virtual Device device() const = 0;
};

// Host memory from aligned operator new. Used for tests and host-side staging.
class HostAllocator final : public Allocator {
public:
  Result<void*> allocate(std::size_t bytes) override;
  void deallocate(void* ptr) override;
  Device device() const override { return Device::kHost; }
};

// Every allocator guarantees this alignment.
inline constexpr std::size_t kAllocationAlignment = 256;

} // namespace cookillm
