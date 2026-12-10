#include "core/half.hpp"
#include "core/host_backend.hpp"
#include "kernels/int8_linear.hpp"

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

template <typename T> TensorView view(std::vector<T>& data, DType dtype, Dims shape) {
  return TensorView::contiguous(data.data(), dtype, shape, Device::kHost).value();
}

// Packs q values (in [-128, 127]) four to a word, each stored as q + 128.
std::vector<std::int32_t> pack(const std::vector<int>& q) {
  std::vector<std::int32_t> words(q.size() / 4, 0);
  for (std::size_t j = 0; j < q.size(); ++j) {
    const auto stored = static_cast<std::uint32_t>(q[j] + 128);
    words[j / 4] = static_cast<std::int32_t>(static_cast<std::uint32_t>(words[j / 4]) |
                                             (stored << (8 * (j % 4))));
  }
  return words;
}

TEST(Int8Linear, MultipliesRoundedWeightsAndRoundsTheSumOnce) {
  HostBackend backend;
  // Two outputs over 8 inputs in groups of 4. The first group's scale, 1 + 2^-10 in f16, rounds
  // to 1 in bf16, so its weights are the q values themselves.
  std::vector<std::int32_t> weight = pack({1, -2, 3, 127, 0, 0, 0, -128, /**/
                                           -1, 0, 0, 0, 2, 2, 2, 2});
  std::vector<std::uint16_t> scales = {0x3C01, 0x3800, /**/ 0x4000, 0x3400};
  ASSERT_EQ(f16_bits_to_float(scales[0]), 1.0f + 1.0f / 1024);
  std::vector<std::uint16_t> in;
  for (const float v : {1.0f, 1.0f, 1.0f, 0.5f, 9.0f, 9.0f, 9.0f, 0.25f}) {
    in.push_back(float_to_bf16_bits(v));
  }
  const Int8Linear linear = make_int8_linear(backend, view(weight, DType::kI32, {2, 2}),
                                             view(scales, DType::kF16, {2, 2}), 4)
                                .value();
  EXPECT_EQ(linear.in_features, 8);
  EXPECT_EQ(linear.out_features, 2);
  std::vector<std::uint16_t> out(2);
  ASSERT_TRUE(
      int8_linear(backend, view(out, DType::kBF16, {1, 2}), view(in, DType::kBF16, {1, 8}), linear)
          .is_ok());
  // Row 0: 1 - 2 + 3 + 63.5, then -128 * 0.5 * 0.25 = -16.
  EXPECT_EQ(bf16_bits_to_float(out[0]), 1.0f - 2 + 3 + 63.5f - 16);
  // Row 1: -1 * 2, then 2 * 0.25 * (9 + 9 + 9 + 0.25).
  EXPECT_EQ(out[1], float_to_bf16_bits(-2.0f + 0.5f * 27.25f));

  EXPECT_EQ(make_int8_linear(backend, view(weight, DType::kI32, {2, 2}),
                             view(scales, DType::kF16, {2, 2}), 3)
                .status()
                .message(),
            "make_int8_linear: group_size 3 is not a positive multiple of 4 that divides 8 in "
            "features");
  EXPECT_EQ(
      int8_linear(backend, view(out, DType::kBF16, {1, 2}), view(in, DType::kBF16, {2, 4}), linear)
          .message(),
      "int8_linear: in has shape [2,4], expected [2,8]");
}

} // namespace
} // namespace cookillm
