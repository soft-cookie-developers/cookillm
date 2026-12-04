#pragma once

// A bump allocator over one DeviceBuffer. Allocation moves an offset forward; memory is given back
// only all at once (reset) or back to a saved mark. Meant for per-step scratch space whose lifetime
// is one forward pass.

#include "core/device_buffer.hpp"
#include "core/status.hpp"

#include <cstddef>
#include <utility>

namespace cookillm {

class DeviceArena {
public:
  // A saved position, for releasing everything allocated after it.
  struct Mark {
    std::size_t offset = 0;
  };

  // Reserves `capacity` bytes from `allocator` in one allocation.
  static Result<DeviceArena> create(Allocator& allocator, std::size_t capacity);

  // `bytes` from the arena, aligned to `alignment` (a power of two, at most kAllocationAlignment).
  // Zero bytes is allowed and returns an aligned pointer without using space. Fails with
  // kOutOfMemory when the arena cannot fit the request; the arena is unchanged in that case.
  Result<void*> allocate(std::size_t bytes, std::size_t alignment = kAllocationAlignment);

  Mark mark() const { return Mark{used_}; }

  // Releases everything allocated after `mark`. Fails if `mark` is ahead of the current offset.
  Status release_to(Mark mark);

  // Releases everything.
  void reset() { used_ = 0; }

  std::size_t capacity() const { return buffer_.size(); }
  std::size_t used() const { return used_; }
  std::size_t available() const { return capacity() - used_; }
  // Most bytes ever in use at once since creation.
  std::size_t high_water() const { return high_water_; }
  Device device() const { return buffer_.device(); }

private:
  explicit DeviceArena(DeviceBuffer buffer) : buffer_(std::move(buffer)) {}

  DeviceBuffer buffer_;
  std::size_t used_ = 0;
  std::size_t high_water_ = 0;
};

} // namespace cookillm
