#include "runtime/step_tokens.hpp"

#include <cstddef>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

// A session's bytes: a fixed cache plus a workspace that grows with the step.
std::size_t bytes_for(int step) {
  return 1000 + static_cast<std::size_t>(step) * 10;
}

TEST(LargestFittingStep, TakesTheLargestStepThatFits) {
  EXPECT_EQ(largest_fitting_step(bytes_for, 1000 + 2048 * 10, 1, 1 << 20).value(), 2048);
  EXPECT_EQ(largest_fitting_step(bytes_for, 1000 + 2047 * 10, 1, 1 << 20).value(), 1024);
  EXPECT_EQ(largest_fitting_step(bytes_for, 1000 + 300 * 10, 1, 1 << 20).value(), 256);
}

TEST(LargestFittingStep, StaysWithinTheBounds) {
  EXPECT_EQ(largest_fitting_step(bytes_for, 1 << 30, 1, 600).value(), 512);
  EXPECT_EQ(largest_fitting_step(bytes_for, 1 << 30, 3, 3).value(), 3);
  // Below every power of two that fits, `least` itself.
  EXPECT_EQ(largest_fitting_step(bytes_for, 1000 + 7 * 10, 6, 4096).value(), 6);
}

TEST(LargestFittingStep, ReportsWhenNothingFits) {
  EXPECT_EQ(largest_fitting_step(bytes_for, 1000, 1, 4096).status().code(),
            StatusCode::kOutOfMemory);
  EXPECT_EQ(largest_fitting_step(bytes_for, 1 << 30, 8, 4).status().code(),
            StatusCode::kInvalidArgument);
}

} // namespace
} // namespace cookillm
