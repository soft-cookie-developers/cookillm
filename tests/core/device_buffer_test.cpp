#include "core/device_buffer.hpp"
#include "counting_allocator.hpp"

#include <cstdint>
#include <utility>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

using testing::CountingAllocator;

TEST(DeviceBuffer, AllocatesOnceAndFreesOnDestruction) {
  CountingAllocator allocator;
  {
    auto buffer = DeviceBuffer::create(allocator, 1000);
    ASSERT_TRUE(buffer.is_ok());
    EXPECT_EQ(buffer.value().size(), 1000u);
    EXPECT_EQ(buffer.value().device(), Device::kCuda);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(buffer.value().data()) % kAllocationAlignment, 0u);
    EXPECT_EQ(allocator.allocations, 1);
    EXPECT_EQ(allocator.live.size(), 1u);
  }
  EXPECT_EQ(allocator.deallocations, 1);
  EXPECT_TRUE(allocator.live.empty());
}

TEST(DeviceBuffer, RejectsZeroBytes) {
  CountingAllocator allocator;
  EXPECT_EQ(DeviceBuffer::create(allocator, 0).status().code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(allocator.allocations, 0);
}

TEST(DeviceBuffer, PropagatesAllocatorFailure) {
  CountingAllocator allocator;
  allocator.fail_next = true;
  EXPECT_EQ(DeviceBuffer::create(allocator, 64).status().code(), StatusCode::kOutOfMemory);
  EXPECT_EQ(allocator.deallocations, 0);
}

TEST(DeviceBuffer, MoveTransfersOwnership) {
  CountingAllocator allocator;
  DeviceBuffer a = DeviceBuffer::create(allocator, 128).value();
  void* data = a.data();

  DeviceBuffer b = std::move(a);
  EXPECT_TRUE(a.empty());
  EXPECT_EQ(b.data(), data);

  DeviceBuffer c = DeviceBuffer::create(allocator, 64).value();
  c = std::move(b); // frees c's original block, takes b's
  EXPECT_EQ(allocator.deallocations, 1);
  EXPECT_EQ(c.data(), data);
  EXPECT_EQ(allocator.live.size(), 1u);

  c.reset();
  EXPECT_TRUE(c.empty());
  EXPECT_TRUE(allocator.live.empty());
  EXPECT_EQ(allocator.deallocations, 2);
}

} // namespace
} // namespace cookillm
