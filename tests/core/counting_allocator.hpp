#pragma once

// A host allocator that records calls and can be told to fail, for testing buffer and arena
// bookkeeping without a GPU.

#include "core/allocator.hpp"

#include <cstddef>
#include <set>

namespace cookillm::testing {

class CountingAllocator final : public Allocator {
public:
  Result<void*> allocate(std::size_t bytes) override {
    ++allocations;
    last_request = bytes;
    if (fail_next) {
      fail_next = false;
      return Status(StatusCode::kOutOfMemory, "told to fail");
    }
    Result<void*> ptr = host_.allocate(bytes);
    if (ptr.is_ok()) {
      live.insert(ptr.value());
    }
    return ptr;
  }

  void deallocate(void* ptr) override {
    ++deallocations;
    live.erase(ptr);
    host_.deallocate(ptr);
  }

  Device device() const override { return Device::kCuda; }

  int allocations = 0;
  int deallocations = 0;
  std::size_t last_request = 0;
  bool fail_next = false;
  std::set<void*> live;

private:
  HostAllocator host_;
};

} // namespace cookillm::testing
