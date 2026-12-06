#pragma once

// The backend for the host CPU. Work runs synchronously on the calling thread, so synchronize()
// has nothing to wait for. It serves host reference kernels and tests that need a Backend.

#include "core/allocator.hpp"
#include "core/backend.hpp"

#include <cstring>

namespace cookillm {

class HostBackend final : public Backend {
public:
  HostBackend() = default;

  Device device() const override { return Device::kHost; }
  Allocator& allocator() override { return allocator_; }
  Status synchronize() override { return Status::ok(); }

  Status copy_to_device(void* dst, const void* src, std::size_t bytes) override {
    std::memcpy(dst, src, bytes);
    return Status::ok();
  }
  Status copy_to_host(void* dst, const void* src, std::size_t bytes) override {
    std::memcpy(dst, src, bytes);
    return Status::ok();
  }
  Status fill_zero(void* dst, std::size_t bytes) override {
    std::memset(dst, 0, bytes);
    return Status::ok();
  }

private:
  HostAllocator allocator_;
};

} // namespace cookillm
