#include "core/half.hpp"
#include "core/host_backend.hpp"
#include "kernels/norm.hpp"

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

TensorView view(void* data, DType dtype, Dims shape) {
  return TensorView::contiguous(data, dtype, shape, Device::kHost).value();
}

TEST(RmsNorm, ScalesByOnePlusTheWeight) {
  HostBackend backend;
  // rms of {3, 4, 0, 0} with eps 0-ish is sqrt(25 / 4) = 2.5.
  std::vector<std::uint16_t> in = bf16({3, 4, 0, 0, 1, 1, 1, 1});
  std::vector<std::uint16_t> weight = bf16({0, 1, -1, 0.5f});
  std::vector<std::uint16_t> out(8);
  ASSERT_TRUE(rms_norm(backend, view(out.data(), DType::kBF16, {2, 4}),
                       view(in.data(), DType::kBF16, {2, 4}),
                       view(weight.data(), DType::kBF16, {4}), 1e-12f)
                  .is_ok());
  EXPECT_EQ(out[0], float_to_bf16_bits(1.2f));
  EXPECT_EQ(out[1], float_to_bf16_bits(3.2f));
  EXPECT_EQ(bf16_bits_to_float(out[2]), 0.0f);
  EXPECT_EQ(bf16_bits_to_float(out[4]), 1.0f);
  EXPECT_EQ(bf16_bits_to_float(out[5]), 2.0f);
  EXPECT_EQ(bf16_bits_to_float(out[6]), 0.0f);
  EXPECT_EQ(bf16_bits_to_float(out[7]), 1.5f);
}

TEST(AddRmsNorm, NormsTheUnroundedSumAndKeepsTheRoundedOne) {
  HostBackend backend;
  // 1 + 2^-9 rounds to 1 in bf16. Normed from the float32 sum, the second value is 0.34179688;
  // from the rounded residual it would be 0.34375.
  std::vector<std::uint16_t> x = bf16({1, 0.25f});
  std::vector<std::uint16_t> residual = bf16({1.0f / 512, 0});
  std::vector<std::uint16_t> weight = bf16({0, 0});
  // In place: out is the same memory as in, as the model runs it.
  ASSERT_TRUE(add_rms_norm(backend, view(x.data(), DType::kBF16, {1, 2}),
                           view(residual.data(), DType::kBF16, {1, 2}),
                           view(x.data(), DType::kBF16, {1, 2}),
                           view(weight.data(), DType::kBF16, {2}), 1e-6f)
                  .is_ok());
  EXPECT_EQ(residual, bf16({1, 0.25f}));
  EXPECT_EQ(bf16_bits_to_float(x[0]), 1.375f);
  EXPECT_EQ(bf16_bits_to_float(x[1]), 0.34179688f);
}

TEST(AddRmsNorm, WithAZeroResidualIsTheNormOfItsInput) {
  HostBackend backend;
  std::vector<std::uint16_t> x = bf16({3, 4, 0, -2.5f});
  std::vector<std::uint16_t> residual(4, 0);
  std::vector<std::uint16_t> weight = bf16({0, 1, -1, 0.5f});
  std::vector<std::uint16_t> plain(4);
  std::vector<std::uint16_t> fused(4);
  ASSERT_TRUE(rms_norm(backend, view(plain.data(), DType::kBF16, {1, 4}),
                       view(x.data(), DType::kBF16, {1, 4}), view(weight.data(), DType::kBF16, {4}),
                       1e-6f)
                  .is_ok());
  ASSERT_TRUE(add_rms_norm(backend, view(fused.data(), DType::kBF16, {1, 4}),
                           view(residual.data(), DType::kBF16, {1, 4}),
                           view(x.data(), DType::kBF16, {1, 4}),
                           view(weight.data(), DType::kBF16, {4}), 1e-6f)
                  .is_ok());
  EXPECT_EQ(fused, plain);
  EXPECT_EQ(residual, x);
}

TEST(RmsNorm, ReadsRowsSpacedApart) {
  HostBackend backend;
  // Two rows of 2 taken from a [2, 4] matrix: columns 2 and 3 are not part of the view.
  std::vector<std::uint16_t> in = bf16({1, 1, 9, 9, 2, 2, 9, 9});
  std::vector<std::uint16_t> weight = bf16({0, 0});
  std::vector<std::uint16_t> out(4);
  const TensorView rows =
      TensorView::strided(in.data(), DType::kBF16, {2, 2}, {4, 1}, Device::kHost).value();
  ASSERT_TRUE(rms_norm(backend, view(out.data(), DType::kBF16, {2, 2}), rows,
                       view(weight.data(), DType::kBF16, {2}), 1e-6f)
                  .is_ok());
  for (const std::uint16_t bits : out) {
    EXPECT_NEAR(bf16_bits_to_float(bits), 1.0f, 1.0f / 128);
  }
}

TEST(RmsNormGated, MultipliesByTheWeightAndTheSiluOfTheGate) {
  HostBackend backend;
  std::vector<std::uint16_t> in = bf16({2, 2});
  std::vector<std::uint16_t> gate = bf16({0, 4});
  std::vector<std::uint16_t> weight = bf16({3, 0.5f});
  std::vector<std::uint16_t> out(2);
  ASSERT_TRUE(rms_norm_gated(backend, view(out.data(), DType::kBF16, {1, 2}),
                             view(in.data(), DType::kBF16, {1, 2}),
                             view(gate.data(), DType::kBF16, {1, 2}),
                             view(weight.data(), DType::kBF16, {2}), 1e-12f)
                  .is_ok());
  // The normed values are 1; silu(0) = 0 and silu(4) = 4 / (1 + e^-4), rounded once at the end.
  EXPECT_EQ(bf16_bits_to_float(out[0]), 0.0f);
  EXPECT_EQ(out[1], float_to_bf16_bits(1.0f * 0.5f * (4.0f * (1.0f / (1.0f + std::exp(-4.0f))))));
}

TEST(RmsNorm, RejectsBadArguments) {
  HostBackend backend;
  std::vector<std::uint16_t> buffer(16);
  const TensorView in = view(buffer.data(), DType::kBF16, {2, 4});
  const TensorView weight = view(buffer.data(), DType::kBF16, {4});
  EXPECT_EQ(
      rms_norm(backend, view(buffer.data(), DType::kBF16, {2, 3}), in, weight, 1e-6f).message(),
      "rms_norm: out has shape [2,3], expected [2,4]");
  EXPECT_EQ(rms_norm(backend, in, in, view(buffer.data(), DType::kBF16, {3}), 1e-6f).message(),
            "rms_norm: in has shape [2,4], expected [2,3]");
  EXPECT_EQ(rms_norm(backend, in, in, weight, 0.0f).message(), "rms_norm: eps must be positive");
  const TensorView columns = in.transpose(0, 1).value();
  EXPECT_EQ(rms_norm(backend, view(buffer.data(), DType::kBF16, {4, 2}), columns,
                     view(buffer.data(), DType::kBF16, {2}), 1e-6f)
                .message(),
            "rms_norm: in does not have adjacent elements within a row");
  EXPECT_EQ(
      rms_norm_gated(backend, in, in, view(buffer.data(), DType::kBF16, {2, 2}), weight, 1e-6f)
          .message(),
      "rms_norm_gated: gate has shape [2,2], expected [2,4]");
}

} // namespace
} // namespace cookillm
