// The long runs of a Qwen4 step: the stretches of rows with one slot that are long enough for the
// kernels that take a whole run at once.

#include "model/qwen4/step.hpp"

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm::qwen4 {
namespace {

std::vector<std::int32_t> repeated(std::int32_t slot, std::int64_t count) {
  return std::vector<std::int32_t>(static_cast<std::size_t>(count), slot);
}

std::vector<std::int32_t> joined(std::initializer_list<std::vector<std::int32_t>> parts) {
  std::vector<std::int32_t> all;
  for (const auto& part : parts) {
    all.insert(all.end(), part.begin(), part.end());
  }
  return all;
}

TEST(Qwen4StepTest, ADecodeStepHasNoLongRuns) {
  EXPECT_TRUE(find_long_runs(std::vector<std::int32_t>{0, 1, 2, 3}).empty());
  EXPECT_TRUE(find_long_runs(std::vector<std::int32_t>{}).empty());
}

TEST(Qwen4StepTest, ARunReachesTheThresholdExactly) {
  EXPECT_TRUE(find_long_runs(repeated(5, kLongRunTokens - 1)).empty());
  EXPECT_EQ(find_long_runs(repeated(5, kLongRunTokens)),
            (std::vector<qwen4::Run>{{0, kLongRunTokens}}));
}

TEST(Qwen4StepTest, LongRunsAmongShortOnesKeepTheirRows) {
  const std::vector<std::int32_t> slots = joined({repeated(0, 3), repeated(1, 100), repeated(2, 1),
                                                  repeated(3, kLongRunTokens), repeated(4, 2)});
  EXPECT_EQ(find_long_runs(slots),
            (std::vector<qwen4::Run>{{3, 100}, {3 + 100 + 1, kLongRunTokens}}));
}

} // namespace
} // namespace cookillm::qwen4
