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

TEST(Half, FromFloatRoundsToNearestEven) {
  EXPECT_EQ(float_to_f16_bits(1.0f), 0x3C00);
  EXPECT_EQ(float_to_f16_bits(-5.0f), 0xC500);
  EXPECT_EQ(float_to_f16_bits(65504.0f), 0x7BFF);
  // 1 + 2^-11 is halfway between 1 and the next binary16: ties go to the even 1.
  EXPECT_EQ(float_to_f16_bits(1.0f + std::ldexp(1.0f, -11)), 0x3C00);
  // 1 + 3 * 2^-11 is halfway between odd 0x3C01 and even 0x3C02.
  EXPECT_EQ(float_to_f16_bits(1.0f + 3 * std::ldexp(1.0f, -11)), 0x3C02);
  EXPECT_EQ(float_to_f16_bits(1.0f + std::ldexp(1.0f, -11) + std::ldexp(1.0f, -20)), 0x3C01);
  // A carry out of the significand moves to the next exponent.
  EXPECT_EQ(float_to_f16_bits(2.0f - std::ldexp(1.0f, -12)), 0x4000);
}

TEST(Half, FromFloatSubnormalsAndLimits) {
  EXPECT_EQ(float_to_f16_bits(std::ldexp(1.0f, -24)), 0x0001);
  EXPECT_EQ(float_to_f16_bits(std::ldexp(1.0f, -25)), 0x0000); // tie to even zero
  EXPECT_EQ(float_to_f16_bits(std::ldexp(1.5f, -25)), 0x0001);
  EXPECT_EQ(float_to_f16_bits(std::ldexp(3.0f, -25)), 0x0002); // tie to even 2
  EXPECT_EQ(float_to_f16_bits(std::ldexp(1023.0f, -24)), 0x03FF);
  EXPECT_EQ(float_to_f16_bits(std::ldexp(2047.0f, -25)), 0x0400); // carry into the smallest normal
  EXPECT_EQ(float_to_f16_bits(std::ldexp(1.0f, -40)), 0x0000);
  EXPECT_EQ(float_to_f16_bits(-std::ldexp(1.0f, -24)), 0x8001);
  EXPECT_EQ(float_to_f16_bits(65519.0f), 0x7BFF);
  EXPECT_EQ(float_to_f16_bits(65520.0f), 0x7C00);
  EXPECT_EQ(float_to_f16_bits(-std::numeric_limits<float>::infinity()), 0xFC00);
  EXPECT_TRUE(std::isnan(f16_bits_to_float(float_to_f16_bits(std::nanf("")))));
}

TEST(Half, FromFloatEveryBinary16RoundTrips) {
  for (std::uint32_t bits = 0; bits < 0x10000u; ++bits) {
    const auto h = static_cast<std::uint16_t>(bits);
    if ((h & 0x7C00u) == 0x7C00u && (h & 0x03FFu) != 0) {
      continue; // NaN payloads are not kept
    }
    EXPECT_EQ(float_to_f16_bits(f16_bits_to_float(h)), h) << bits;
  }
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
