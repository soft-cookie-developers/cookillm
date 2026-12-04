#pragma once

// The backend for the host CPU. Work runs synchronously on the calling thread, so synchronize()
// has nothing to wait for. It serves host reference kernels and tests that need a Backend.

#include "core/allocator.hpp"
#include "core/backend.hpp"

namespace cookillm {

class HostBackend final : public Backend {
public:
  HostBackend() = default;

  Device device() const override { return Device::kHost; }
  Allocator& allocator() override { return allocator_; }
  Status synchronize() override { return Status::ok(); }

private:
  HostAllocator allocator_;
};

} // namespace cookillm
