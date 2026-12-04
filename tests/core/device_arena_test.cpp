#include "core/device_arena.hpp"
#include "counting_allocator.hpp"

#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

using testing::CountingAllocator;

std::size_t offset_of(void* base, void* ptr) {
  return static_cast<std::size_t>(static_cast<std::byte*>(ptr) - static_cast<std::byte*>(base));
}

TEST(DeviceArena, ReservesCapacityInOneAllocation) {
  CountingAllocator allocator;
  {
    auto arena = DeviceArena::create(allocator, 4096);
    ASSERT_TRUE(arena.is_ok());
    EXPECT_EQ(arena.value().capacity(), 4096u);
    EXPECT_EQ(arena.value().used(), 0u);
    EXPECT_EQ(allocator.allocations, 1);
    EXPECT_EQ(allocator.last_request, 4096u);
  }
  EXPECT_EQ(allocator.deallocations, 1);
}

TEST(DeviceArena, BumpsWithAlignment) {
  CountingAllocator allocator;
  DeviceArena arena = DeviceArena::create(allocator, 4096).value();

  void* a = arena.allocate(10).value();
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(a) % kAllocationAlignment, 0u);
  EXPECT_EQ(arena.used(), 10u);

  void* b = arena.allocate(4, 16).value();
  EXPECT_EQ(offset_of(a, b), 16u);
  EXPECT_EQ(arena.used(), 20u);

  void* c = arena.allocate(1).value(); // default alignment rounds up to 256
  EXPECT_EQ(offset_of(a, c), 256u);
  EXPECT_EQ(arena.used(), 257u);
  EXPECT_EQ(arena.available(), 4096u - 257u);
}

TEST(DeviceArena, ZeroByteAllocationsUseNoSpace) {
  CountingAllocator allocator;
  DeviceArena arena = DeviceArena::create(allocator, 512).value();
  ASSERT_TRUE(arena.allocate(0).is_ok());
  EXPECT_EQ(arena.used(), 0u);
}

TEST(DeviceArena, FailsCleanlyWhenFull) {
  CountingAllocator allocator;
  DeviceArena arena = DeviceArena::create(allocator, 1024).value();
  ASSERT_TRUE(arena.allocate(1000).is_ok());

  EXPECT_EQ(arena.allocate(100).status().code(), StatusCode::kOutOfMemory);
  EXPECT_EQ(arena.used(), 1000u); // unchanged by the failed request

  // The aligned start (1024) is at capacity, so even 1 byte does not fit; 24 bytes at alignment 1
  // still do.
  EXPECT_EQ(arena.allocate(1).status().code(), StatusCode::kOutOfMemory);
  EXPECT_TRUE(arena.allocate(24, 1).is_ok());
  EXPECT_EQ(arena.available(), 0u);
}

TEST(DeviceArena, RejectsBadAlignment) {
  CountingAllocator allocator;
  DeviceArena arena = DeviceArena::create(allocator, 1024).value();
  EXPECT_EQ(arena.allocate(8, 3).status().code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(arena.allocate(8, 0).status().code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(arena.allocate(8, 512).status().code(), StatusCode::kInvalidArgument);
}

TEST(DeviceArena, MarksReleaseLaterAllocations) {
  CountingAllocator allocator;
  DeviceArena arena = DeviceArena::create(allocator, 4096).value();

  ASSERT_TRUE(arena.allocate(100).is_ok());
  const DeviceArena::Mark mark = arena.mark();
  void* scratch = arena.allocate(1000).value();
  ASSERT_TRUE(arena.allocate(500).is_ok());
  EXPECT_EQ(arena.high_water(), 256u + 1000u + 24u + 500u);

  ASSERT_TRUE(arena.release_to(mark).is_ok());
  EXPECT_EQ(arena.used(), 100u);
  // The same space comes back for the next allocation.
  EXPECT_EQ(arena.allocate(1000).value(), scratch);
  // High water stays at the peak.
  EXPECT_EQ(arena.high_water(), 256u + 1000u + 24u + 500u);

  arena.reset();
  EXPECT_EQ(arena.used(), 0u);
  EXPECT_EQ(arena.release_to(DeviceArena::Mark{64}).code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(allocator.allocations, 1); // no per-request allocator traffic
}

TEST(DeviceArena, CreationPropagatesAllocatorFailure) {
  CountingAllocator allocator;
  allocator.fail_next = true;
  EXPECT_EQ(DeviceArena::create(allocator, 1024).status().code(), StatusCode::kOutOfMemory);
}

} // namespace
} // namespace cookillm
