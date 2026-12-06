#include "core/half.hpp"
#include "core/host_backend.hpp"
#include "kernels/elementwise.hpp"

#include <cmath>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

std::vector<std::uint16_t> bf16(const std::vector<float>& values) {
  std::vector<std::uint16_t> bits;
  for (const float v : values) {
    bits.push_back(float_to_bf16_bits(v));
  }
  return bits;
}

TensorView view(std::vector<std::uint16_t>& data, Dims shape) {
  return TensorView::contiguous(data.data(), DType::kBF16, shape, Device::kHost).value();
}

TEST(SiluMul, RoundsOnceAndMayWriteOverTheGate) {
  HostBackend backend;
  std::vector<std::uint16_t> gate = bf16({0, 1, -3, 20});
  std::vector<std::uint16_t> up = bf16({5, 2, 1, 0.5f});
  std::vector<float> expected;
  for (int i = 0; i < 4; ++i) {
    const float z = bf16_bits_to_float(gate[static_cast<std::size_t>(i)]);
    expected.push_back(bf16_bits_to_float(float_to_bf16_bits(
        z / (1.0f + std::exp(-z)) * bf16_bits_to_float(up[static_cast<std::size_t>(i)]))));
  }
  ASSERT_TRUE(silu_mul(backend, view(gate, {2, 2}), view(gate, {2, 2}), view(up, {2, 2})).is_ok());
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(bf16_bits_to_float(gate[static_cast<std::size_t>(i)]),
              expected[static_cast<std::size_t>(i)]);
  }
  EXPECT_EQ(bf16_bits_to_float(gate[0]), 0.0f);
}

TEST(Add, RoundsTheSumToBf16) {
  HostBackend backend;
  // 256 + 1 is not a bf16 value; it rounds to even, 256.
  std::vector<std::uint16_t> a = bf16({256, 1.5f, -2});
  std::vector<std::uint16_t> b = bf16({1, 2.25f, 2});
  ASSERT_TRUE(add(backend, view(a, {3}), view(a, {3}), view(b, {3})).is_ok());
  EXPECT_EQ(bf16_bits_to_float(a[0]), 256.0f);
  EXPECT_EQ(bf16_bits_to_float(a[1]), 3.75f);
  EXPECT_EQ(bf16_bits_to_float(a[2]), 0.0f);
}

TEST(Add, RejectsMismatchedShapes) {
  HostBackend backend;
  std::vector<std::uint16_t> a(4);
  std::vector<std::uint16_t> b(3);
  EXPECT_EQ(add(backend, view(a, {4}), view(a, {4}), view(b, {3})).message(),
            "add: b has shape [3], expected [4]");
}

} // namespace
} // namespace cookillm
