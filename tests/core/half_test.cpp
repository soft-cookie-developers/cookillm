#include "core/half.hpp"

#include <bit>
#include <cmath>
#include <limits>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

TEST(Half, NormalValues) {
  EXPECT_EQ(f16_bits_to_float(0x3C00), 1.0f);
  EXPECT_EQ(f16_bits_to_float(0x4000), 2.0f);
  EXPECT_EQ(f16_bits_to_float(0x3800), 0.5f);
  EXPECT_EQ(f16_bits_to_float(0xC500), -5.0f);
  EXPECT_EQ(f16_bits_to_float(0x7BFF), 65504.0f);
  EXPECT_EQ(f16_bits_to_float(0x2E66), 0.0999755859375f);
}

TEST(Half, ZerosAndSubnormals) {
  EXPECT_EQ(f16_bits_to_float(0x0000), 0.0f);
  EXPECT_TRUE(std::signbit(f16_bits_to_float(0x8000)));
  EXPECT_EQ(f16_bits_to_float(0x0001), std::ldexp(1.0f, -24));
  EXPECT_EQ(f16_bits_to_float(0x03FF), std::ldexp(1023.0f, -24));
  EXPECT_EQ(f16_bits_to_float(0x8001), -std::ldexp(1.0f, -24));
}

TEST(Half, InfinityAndNan) {
  EXPECT_EQ(f16_bits_to_float(0x7C00), std::numeric_limits<float>::infinity());
  EXPECT_EQ(f16_bits_to_float(0xFC00), -std::numeric_limits<float>::infinity());
  EXPECT_TRUE(std::isnan(f16_bits_to_float(0x7E00)));
}

TEST(BFloat16, ExactValuesRoundTrip) {
  for (const float v : {0.0f, 1.0f, -2.5f, 0.0078125f, 3.0e38f, -1.0e-38f}) {
    const float rounded = bf16_bits_to_float(float_to_bf16_bits(v));
    EXPECT_EQ(bf16_bits_to_float(float_to_bf16_bits(rounded)), rounded) << v;
  }
  EXPECT_EQ(float_to_bf16_bits(1.0f), 0x3F80);
  EXPECT_EQ(float_to_bf16_bits(-2.0f), 0xC000);
  EXPECT_EQ(bf16_bits_to_float(0x3F80), 1.0f);
}

TEST(BFloat16, RoundsToNearestEven) {
  // 1 + 2^-8 is halfway between 1 and 1 + 2^-7: ties go to the even mantissa, 1.
  EXPECT_EQ(float_to_bf16_bits(1.00390625f), 0x3F80);
  // 1 + 3 * 2^-8 is halfway between 1 + 2^-7 and 1 + 2^-6: ties go to 1 + 2^-6.
  EXPECT_EQ(float_to_bf16_bits(1.01171875f), 0x3F82);
  // Just above halfway rounds up.
  EXPECT_EQ(float_to_bf16_bits(std::nextafter(1.00390625f, 2.0f)), 0x3F81);
}

TEST(BFloat16, InfinityNanAndOverflow) {
  EXPECT_EQ(float_to_bf16_bits(std::numeric_limits<float>::infinity()), 0x7F80);
  EXPECT_TRUE(std::isnan(bf16_bits_to_float(float_to_bf16_bits(std::nanf("")))));
  // A NaN whose payload sits only in the low bits must stay NaN.
  EXPECT_TRUE(
      std::isnan(bf16_bits_to_float(float_to_bf16_bits(std::bit_cast<float>(0x7F800001u)))));
  // The largest float rounds up to infinity, as round-to-nearest requires.
  EXPECT_EQ(float_to_bf16_bits(std::numeric_limits<float>::max()), 0x7F80);
}

} // namespace
} // namespace cookillm
