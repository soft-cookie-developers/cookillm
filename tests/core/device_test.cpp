#include "core/device.hpp"
#include "core/tensor_view.hpp"

#include <array>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

TEST(Device, Names) {
  EXPECT_EQ(device_name(Device::kHost), "host");
  EXPECT_EQ(device_name(Device::kCuda), "cuda");
  EXPECT_EQ(device_name(Device::kMetal), "metal");
}

TEST(Device, ViewsCarryTheirDevice) {
  std::array<float, 6> storage{};
  const TensorView view =
      TensorView::contiguous(storage.data(), DType::kF32, Dims({2, 3}), Device::kMetal).value();
  EXPECT_EQ(view.device(), Device::kMetal);
  EXPECT_EQ(view.transpose(0, 1).value().device(), Device::kMetal);
}

} // namespace
} // namespace cookillm
