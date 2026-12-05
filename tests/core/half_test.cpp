#include "core/half.hpp"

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

} // namespace
} // namespace cookillm
