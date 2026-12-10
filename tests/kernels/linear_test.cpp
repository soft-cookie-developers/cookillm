#include "core/device_arena.hpp"
#include "core/half.hpp"
#include "core/host_backend.hpp"
#include "kernels/linear.hpp"

#include <array>
#include <cstdint>
#include <random>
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

TEST(Int4LinearHostLayouts, DequantizedWeightsGiveTheSameBitsAsPacked) {
  // Random weights over two groups of 128, with scales that are not bf16 values, so the bf16
  // rounding of the scale and of each product both matter.
  constexpr std::int64_t kOut = 24;
  constexpr std::int64_t kIn = 256;
  constexpr int kGroup = 128;
  constexpr std::int64_t kRows = 3;
  std::mt19937 random(20261207);
  std::uniform_int_distribution<std::uint32_t> word(0, 0xFFFFFFFFu);
  std::uniform_real_distribution<float> value(-2.0f, 2.0f);
  std::vector<std::uint32_t> packed(static_cast<std::size_t>(kOut * kIn / 8));
  for (std::uint32_t& w : packed) {
    w = word(random);
  }
  std::vector<std::uint16_t> scales(static_cast<std::size_t>(kOut * kIn / kGroup));
  for (std::size_t i = 0; i < scales.size(); ++i) {
    // f16 scales near 1/64 with low mantissa bits set.
    scales[i] = static_cast<std::uint16_t>(0x2401 + 37 * i);
  }
  std::vector<float> x(static_cast<std::size_t>(kRows * kIn));
  for (float& v : x) {
    v = value(random);
  }
  const std::vector<std::uint16_t> in = bf16(x);

  const auto host = [](void* data, DType dtype, Dims shape) {
    return TensorView::contiguous(data, dtype, shape, Device::kHost).value();
  };
  // Prepares into an arena of exactly the size int4_linear_weight_bytes gives, then multiplies.
  const auto run = [&](HostBackend& backend, Int4Linear& weights) {
    const std::size_t capacity = int4_linear_weight_bytes(backend, kOut, kIn, kGroup);
    DeviceArena arena = DeviceArena::create(backend.allocator(), capacity).value();
    weights = prepare_int4_linear(backend, arena, host(packed.data(), DType::kI32, {kOut, kIn / 8}),
                                  host(scales.data(), DType::kF16, {kOut, kIn / kGroup}), kGroup)
                  .value();
    std::vector<std::uint16_t> out(static_cast<std::size_t>(kRows * kOut));
    std::vector<std::uint16_t> input = in;
    const Status status =
        int4_linear(backend, host(out.data(), DType::kBF16, {kRows, kOut}),
                    host(input.data(), DType::kBF16, {kRows, kIn}), weights, arena);
    EXPECT_TRUE(status.is_ok()) << status.to_string();
    return out;
  };

  HostBackend packed_backend;
  HostBackend dequantizing_backend(HostBackendOptions{.dequantize_int4 = true});
  Int4Linear packed_weights;
  Int4Linear dequantized_weights;
  const std::vector<std::uint16_t> packed_out = run(packed_backend, packed_weights);
  const std::vector<std::uint16_t> dequantized_out = run(dequantizing_backend, dequantized_weights);

  EXPECT_EQ(packed_out, dequantized_out);
  EXPECT_EQ(packed_weights.weight.dtype(), DType::kI32);
  EXPECT_EQ(dequantized_weights.weight.dtype(), DType::kBF16);
  EXPECT_EQ(dequantized_weights.weight.shape(), Dims({kOut, kIn}));
  EXPECT_EQ(dequantized_weights.scales.data(), nullptr);
  // Half a byte per weight, then 96 bytes of scales, each rounded up to 256; two bytes per weight.
  EXPECT_EQ(int4_linear_weight_bytes(packed_backend, kOut, kIn, kGroup),
            std::size_t{kOut * kIn / 2 + 256});
  EXPECT_EQ(int4_linear_weight_bytes(dequantizing_backend, kOut, kIn, kGroup),
            std::size_t{kOut * kIn * 2});
}

} // namespace
} // namespace cookillm
