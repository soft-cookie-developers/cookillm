#include "core/device_buffer.hpp"

#include <utility>

namespace cookillm {

Result<DeviceBuffer> DeviceBuffer::create(Allocator& allocator, std::size_t bytes) {
  if (bytes == 0) {
    return Status(StatusCode::kInvalidArgument, "cannot allocate a zero-byte buffer");
  }
  void* data = nullptr;
  COOKILLM_ASSIGN_OR_RETURN(data, allocator.allocate(bytes));
  return DeviceBuffer(&allocator, data, bytes);
}

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept
    : allocator_(std::exchange(other.allocator_, nullptr)),
      data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)) {}

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
  if (this != &other) {
    reset();
    allocator_ = std::exchange(other.allocator_, nullptr);
    data_ = std::exchange(other.data_, nullptr);
    size_ = std::exchange(other.size_, 0);
  }
  return *this;
}

DeviceBuffer::~DeviceBuffer() {
  reset();
}

Device DeviceBuffer::device() const {
  return allocator_ != nullptr ? allocator_->device() : Device::kHost;
}

void DeviceBuffer::reset() {
  if (data_ != nullptr) {
    allocator_->deallocate(data_);
  }
  allocator_ = nullptr;
  data_ = nullptr;
  size_ = 0;
}

} // namespace cookillm
