#include "core/backend.hpp"
#include "core/device_buffer.hpp"
#include "core/host_backend.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

TEST(HostBackend, RunsOnTheHostWithHostMemory) {
  HostBackend backend;
  EXPECT_EQ(backend.device(), Device::kHost);
  EXPECT_EQ(backend.allocator().device(), Device::kHost);
  EXPECT_TRUE(backend.synchronize().is_ok());

  auto buffer = DeviceBuffer::create(backend.allocator(), 512);
  ASSERT_TRUE(buffer.is_ok()) << buffer.status().to_string();
  EXPECT_EQ(buffer.value().device(), Device::kHost);

  std::array<std::uint8_t, 8> bytes = {1, 2, 3, 4, 5, 6, 7, 8};
  ASSERT_TRUE(backend.fill_zero(bytes.data() + 2, 4).is_ok());
  EXPECT_EQ(bytes, (std::array<std::uint8_t, 8>{1, 2, 0, 0, 0, 0, 7, 8}));
}

TEST(HostBackend, HasNoFreeMemoryBoundOfItsOwn) {
  HostBackend backend;
  const Result<std::optional<std::size_t>> free = backend.free_memory();
  ASSERT_TRUE(free.is_ok());
  EXPECT_FALSE(free.value().has_value());
}

TEST(HostBackend, CannotRecordWork) {
  HostBackend backend;
  EXPECT_FALSE(backend.can_record());
  bool queued = false;
  const Result<std::unique_ptr<Recording>> recorded = backend.record([&]() -> Status {
    queued = true;
    return Status::ok();
  });
  EXPECT_FALSE(recorded.is_ok());
  EXPECT_FALSE(queued);
}

TEST(RequireDevice, AcceptsViewsOnTheBackendDevice) {
  HostBackend backend;
  std::array<float, 4> storage{};
  const TensorView view =
      TensorView::contiguous(storage.data(), DType::kF32, Dims({4}), Device::kHost).value();
  EXPECT_TRUE(require_device(backend, view, "input").is_ok());
}

TEST(RequireDevice, NamesTheTensorAndBothDevices) {
  HostBackend backend;
  std::array<float, 4> storage{};
  const TensorView view =
      TensorView::contiguous(storage.data(), DType::kF32, Dims({4}), Device::kMetal).value();
  const Status status = require_device(backend, view, "weight");
  EXPECT_EQ(status.code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(status.message(), "weight is on metal but the backend runs on host");
}

} // namespace
} // namespace cookillm
