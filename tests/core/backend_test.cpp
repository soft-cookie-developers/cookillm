#include "core/backend.hpp"
#include "core/device_buffer.hpp"
#include "core/host_backend.hpp"

#include <array>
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
