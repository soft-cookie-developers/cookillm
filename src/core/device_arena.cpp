#include "core/device_arena.hpp"

#include <algorithm>
#include <bit>
#include <string>
#include <utility>

namespace cookillm {

Result<DeviceArena> DeviceArena::create(Allocator& allocator, std::size_t capacity) {
  DeviceBuffer buffer;
  COOKILLM_ASSIGN_OR_RETURN(buffer, DeviceBuffer::create(allocator, capacity));
  return DeviceArena(std::move(buffer));
}

Result<void*> DeviceArena::allocate(std::size_t bytes, std::size_t alignment) {
  if (!std::has_single_bit(alignment) || alignment > kAllocationAlignment) {
    return Status(StatusCode::kInvalidArgument, "alignment " + std::to_string(alignment) +
                                                    " must be a power of two no larger than " +
                                                    std::to_string(kAllocationAlignment));
  }
  // The base pointer is aligned to kAllocationAlignment, so aligning the offset aligns the pointer.
  const std::size_t start = (used_ + alignment - 1) & ~(alignment - 1);
  if (start > capacity() || bytes > capacity() - start) {
    return Status(StatusCode::kOutOfMemory, "arena needs " + std::to_string(bytes) +
                                                " bytes at offset " + std::to_string(start) +
                                                " but holds " + std::to_string(capacity()));
  }
  used_ = start + bytes;
  high_water_ = std::max(high_water_, used_);
  return static_cast<void*>(static_cast<std::byte*>(buffer_.data()) + start);
}

Status DeviceArena::release_to(Mark mark) {
  if (mark.offset > used_) {
    return Status(StatusCode::kInvalidArgument, "mark at " + std::to_string(mark.offset) +
                                                    " is ahead of the arena offset " +
                                                    std::to_string(used_));
  }
  used_ = mark.offset;
  return Status::ok();
}

} // namespace cookillm
