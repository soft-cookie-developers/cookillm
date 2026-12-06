#include "kernels/cuda/marlin/scale_layout.hpp"

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

using marlin_layout::scale_source;

TEST(MarlinScaleLayout, ReordersEachRunOf64) {
  // n = 128 features, 3 groups. Position 1 of the first run takes entry 8 of the transposed
  // array: group 0, feature 8, which is checkpoint index 8 * 3 + 0.
  EXPECT_EQ(scale_source(0, 128, 3), 0);
  EXPECT_EQ(scale_source(1, 128, 3), 8 * 3);
  EXPECT_EQ(scale_source(8, 128, 3), 1 * 3);
  EXPECT_EQ(scale_source(63, 128, 3), 63 * 3);
  // Position 130 is in run 2, which covers group 1, features 0 to 63; within-run 2 takes 16.
  EXPECT_EQ(scale_source(130, 128, 3), 16 * 3 + 1);
}

TEST(MarlinScaleLayout, IsAPermutation) {
  constexpr std::int64_t kN = 192;
  constexpr std::int64_t kGroups = 5;
  std::vector<int> hits(kN * kGroups, 0);
  for (std::int64_t i = 0; i < kN * kGroups; ++i) {
    const std::int64_t source = scale_source(i, kN, kGroups);
    ASSERT_GE(source, 0);
    ASSERT_LT(source, kN * kGroups);
    ++hits[static_cast<std::size_t>(source)];
  }
  for (const int h : hits) {
    EXPECT_EQ(h, 1);
  }
}

} // namespace
} // namespace cookillm
