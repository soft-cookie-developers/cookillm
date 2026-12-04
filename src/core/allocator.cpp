#include "core/allocator.hpp"

#include <new>
#include <string>

namespace cookillm {

Result<void*> HostAllocator::allocate(std::size_t bytes) {
  void* ptr = ::operator new(bytes, std::align_val_t(kAllocationAlignment), std::nothrow);
  if (ptr == nullptr) {
    return Status(StatusCode::kOutOfMemory,
                  "host allocation of " + std::to_string(bytes) + " bytes failed");
  }
  return ptr;
}

void HostAllocator::deallocate(void* ptr) {
  ::operator delete(ptr, std::align_val_t(kAllocationAlignment));
}

} // namespace cookillm
