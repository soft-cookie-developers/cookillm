#include "core/device_arena.hpp"
#include "core/host_backend.hpp"
#include "counting_allocator.hpp"
#include "io/checkpoint.hpp"
#include "model/weights.hpp"
#include "safetensors_writer.hpp"
#include "support/temp_dir.hpp"

#include <cstring>
#include <string>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

class UploadTensorTest : public ::testing::Test {
protected:
  void SetUp() override {
    dir_.write(
        "model.safetensors",
        testing::safetensors_bytes(R"({"a":{"dtype":"I32","shape":[2,2],"data_offsets":[0,16]},)"
                                   R"("b":{"dtype":"F16","shape":[3],"data_offsets":[16,22]}})",
                                   "0123456789abcdefXYZxyz"));
    checkpoint_ = ShardedCheckpoint::open(dir_.path()).value();
  }

  testing::TempDir dir_;
  ShardedCheckpoint checkpoint_;
  HostBackend backend_;
};

TEST_F(UploadTensorTest, CopiesTheBytesAndDescribesThem) {
  DeviceArena arena = DeviceArena::create(backend_.allocator(), 1024).value();
  auto a = upload_tensor(backend_, arena, checkpoint_, "a");
  auto b = upload_tensor(backend_, arena, checkpoint_, "b");
  ASSERT_TRUE(a.is_ok()) << a.status().to_string();
  ASSERT_TRUE(b.is_ok()) << b.status().to_string();
  ASSERT_TRUE(backend_.synchronize().is_ok());

  EXPECT_EQ(a.value().dtype(), DType::kI32);
  EXPECT_EQ(a.value().shape(), Dims({2, 2}));
  EXPECT_EQ(a.value().device(), Device::kHost);
  EXPECT_EQ(std::memcmp(a.value().data(), "0123456789abcdef", 16), 0);
  EXPECT_EQ(std::memcmp(b.value().data(), "XYZxyz", 6), 0);
  // Each tensor starts on an allocation boundary.
  EXPECT_EQ(arena.used(), kAllocationAlignment + 6);
}

TEST_F(UploadTensorTest, UnknownNameIsNotFound) {
  DeviceArena arena = DeviceArena::create(backend_.allocator(), 1024).value();
  EXPECT_EQ(upload_tensor(backend_, arena, checkpoint_, "c").status().code(),
            StatusCode::kNotFound);
  EXPECT_EQ(arena.used(), 0u);
}

TEST_F(UploadTensorTest, FullArenaIsOutOfMemoryAndUnchanged) {
  DeviceArena arena = DeviceArena::create(backend_.allocator(), 8).value();
  EXPECT_EQ(upload_tensor(backend_, arena, checkpoint_, "a").status().code(),
            StatusCode::kOutOfMemory);
  EXPECT_EQ(arena.used(), 0u);
}

TEST_F(UploadTensorTest, RejectsAnArenaOnAnotherDevice) {
  testing::CountingAllocator cuda_like; // Reports Device::kCuda.
  DeviceArena arena = DeviceArena::create(cuda_like, 1024).value();
  const Status status = upload_tensor(backend_, arena, checkpoint_, "a").status();
  EXPECT_EQ(status.code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(status.message(), "arena memory is on cuda but the backend runs on host");
}

} // namespace
} // namespace cookillm
