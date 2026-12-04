#pragma once

// An owning, move-only block of memory from an Allocator, freed when the buffer is destroyed.

#include "core/allocator.hpp"
#include "core/status.hpp"

#include <cstddef>

namespace cookillm {

class DeviceBuffer {
public:
  DeviceBuffer() = default;

  // Allocates `bytes` (greater than zero) from `allocator`, which must outlive the buffer.
  static Result<DeviceBuffer> create(Allocator& allocator, std::size_t bytes);

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept;
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;
  ~DeviceBuffer();

  void* data() const { return data_; }
  std::size_t size() const { return size_; }
  bool empty() const { return data_ == nullptr; }
  Device device() const;

  // Frees the memory now. The buffer becomes empty.
  void reset();

private:
  DeviceBuffer(Allocator* allocator, void* data, std::size_t size)
      : allocator_(allocator), data_(data), size_(size) {}

  Allocator* allocator_ = nullptr;
  void* data_ = nullptr;
  std::size_t size_ = 0;
};

} // namespace cookillm
