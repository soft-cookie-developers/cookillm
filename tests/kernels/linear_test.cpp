#include "core/device_arena.hpp"
#include "core/half.hpp"
#include "core/host_backend.hpp"
#include "kernels/linear.hpp"

#include <array>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

std::uint32_t pack(const std::array<int, 8>& q) {
  std::uint32_t word = 0;
  for (int i = 0; i < 8; ++i) {
    word |= static_cast<std::uint32_t>(q[static_cast<std::size_t>(i)] + 8) << (4 * i);
  }
  return word;
}

std::vector<std::uint16_t> bf16(const std::vector<float>& values) {
  std::vector<std::uint16_t> bits;
  for (const float v : values) {
    bits.push_back(float_to_bf16_bits(v));
  }
  return bits;
}

class Int4LinearTest : public ::testing::Test {
protected:
  TensorView view(void* data, DType dtype, Dims shape, Device device = Device::kHost) {
    return TensorView::contiguous(data, dtype, shape, device).value();
  }

  HostBackend backend_;
  DeviceArena arena_ = DeviceArena::create(backend_.allocator(), 4096).value();
};

TEST_F(Int4LinearTest, MultipliesByTheDequantizedWeights) {
  // Two output features over 16 inputs in groups of 8. Row 0 has scales 1 and 2, row 1 has 0.5
  // and -1.
  std::vector<std::uint32_t> packed = {
      pack({1, 0, 0, 0, 0, 0, 0, -1}), pack({0, 1, 0, 0, 0, 0, 0, 0}),
      pack({2, 2, 0, 0, 0, 0, 0, 0}), pack({0, 0, 0, 0, 0, 0, 0, 7})};
  std::vector<std::uint16_t> scales = {0x3C00, 0x4000, 0x3800, 0xBC00};
  const Int4Linear weights =
      prepare_int4_linear(backend_, arena_, view(packed.data(), DType::kI32, {2, 2}),
                          view(scales.data(), DType::kF16, {2, 2}), 8)
          .value();
  EXPECT_EQ(weights.in_features, 16);
  EXPECT_EQ(weights.out_features, 2);

  std::vector<float> x(16, 0.0f);
  x[0] = 3.0f;
  x[1] = 5.0f;
  x[7] = 0.25f;
  x[9] = -4.0f;
  x[15] = 1.0f;
  std::vector<std::uint16_t> in = bf16(x);
  std::vector<std::uint16_t> out(2);
  ASSERT_TRUE(int4_linear(backend_, view(out.data(), DType::kBF16, {1, 2}),
                          view(in.data(), DType::kBF16, {1, 16}), weights, arena_)
                  .is_ok());
  // Row 0: 3 * 1 + 0.25 * -1 + -4 * (1 * 2) = -5.25. Row 1: (3 + 5) * (2 * 0.5) + 1 * (7 * -1) = 1.
  EXPECT_EQ(bf16_bits_to_float(out[0]), -5.25f);
  EXPECT_EQ(bf16_bits_to_float(out[1]), 1.0f);
}

TEST_F(Int4LinearTest, RoundsScalesAndProductsToBf16) {
  // Scale 1 + 2^-10 is exact in F16 and rounds to 1 in bf16. q = 3 gives exactly 3.
  std::vector<std::uint32_t> packed = {pack({3, 0, 0, 0, 0, 0, 0, 0})};
  std::vector<std::uint16_t> scales = {0x3C01};
  const Int4Linear weights =
      prepare_int4_linear(backend_, arena_, view(packed.data(), DType::kI32, {1, 1}),
                          view(scales.data(), DType::kF16, {1, 1}), 8)
          .value();
  std::vector<std::uint16_t> in = bf16({1, 0, 0, 0, 0, 0, 0, 0});
  std::vector<std::uint16_t> out(1);
  ASSERT_TRUE(int4_linear(backend_, view(out.data(), DType::kBF16, {1, 1}),
                          view(in.data(), DType::kBF16, {1, 8}), weights, arena_)
                  .is_ok());
  EXPECT_EQ(bf16_bits_to_float(out[0]), 3.0f);
}

TEST_F(Int4LinearTest, AcceptsZeroRows) {
  std::vector<std::uint32_t> packed = {pack({3, 0, 0, 0, 0, 0, 0, 0})};
  std::vector<std::uint16_t> scales = {0x3C00};
  const Int4Linear weights =
      prepare_int4_linear(backend_, arena_, view(packed.data(), DType::kI32, {1, 1}),
                          view(scales.data(), DType::kF16, {1, 1}), 8)
          .value();
  std::uint16_t unused = 0;
  EXPECT_TRUE(int4_linear(backend_, view(&unused, DType::kBF16, {0, 1}),
                          view(&unused, DType::kBF16, {0, 8}), weights, arena_)
                  .is_ok());
}

TEST_F(Int4LinearTest, RejectsBadArguments) {
  std::vector<std::uint32_t> packed(4);
  std::vector<std::uint16_t> scales(4);
  const TensorView packed_view = view(packed.data(), DType::kI32, {2, 2});
  const TensorView scales_view = view(scales.data(), DType::kF16, {2, 2});
  auto prepare_message = [&](const TensorView& p, const TensorView& s, int group) {
    const auto result = prepare_int4_linear(backend_, arena_, p, s, group);
    EXPECT_EQ(result.status().code(), StatusCode::kInvalidArgument);
    return result.status().message();
  };
  EXPECT_NE(prepare_message(packed_view, scales_view, 12).find("multiple of 8"), std::string::npos);
  EXPECT_NE(prepare_message(packed_view, view(scales.data(), DType::kF16, {2, 1}), 8)
                .find("scales has shape [2,1], expected [2,2]"),
            std::string::npos);
  EXPECT_NE(prepare_message(packed_view, view(scales.data(), DType::kBF16, {2, 2}), 8)
                .find("scales is BF16, expected F16"),
            std::string::npos);

  const Int4Linear weights =
      prepare_int4_linear(backend_, arena_, packed_view, scales_view, 8).value();
  std::vector<std::uint16_t> in(32);
  std::vector<std::uint16_t> out(4);
  auto linear_message = [&](const TensorView& o, const TensorView& i) {
    const Status status = int4_linear(backend_, o, i, weights, arena_);
    EXPECT_EQ(status.code(), StatusCode::kInvalidArgument);
    return status.message();
  };
  EXPECT_NE(
      linear_message(view(out.data(), DType::kBF16, {2, 2}), view(in.data(), DType::kBF16, {2, 8}))
          .find("in has shape [2,8], expected [2,16]"),
      std::string::npos);
  EXPECT_NE(
      linear_message(view(out.data(), DType::kBF16, {1, 2}), view(in.data(), DType::kBF16, {2, 16}))
          .find("out has shape [1,2], expected [2,2]"),
      std::string::npos);
  EXPECT_NE(
      linear_message(view(out.data(), DType::kF32, {1, 2}), view(in.data(), DType::kBF16, {1, 16}))
          .find("out is F32, expected BF16"),
      std::string::npos);

  Int4Linear elsewhere = weights;
  elsewhere.weight = view(packed.data(), DType::kI32, {2, 2}, Device::kCuda);
  EXPECT_EQ(int4_linear(backend_, view(out.data(), DType::kBF16, {1, 2}),
                        view(in.data(), DType::kBF16, {1, 16}), elsewhere, arena_)
                .message(),
            "weights is on cuda but the backend runs on host");
}

} // namespace
} // namespace cookillm
