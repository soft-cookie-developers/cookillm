#include "runtime/logprobs.hpp"

#include <cmath>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

TEST(TopLogprobs, IsTheLogSoftmaxMostProbableFirst) {
  const std::vector<float> logits = {0.0f, 2.0f, 1.0f, 2.0f};
  const double normalizer = std::log(1.0 + 2.0 * std::exp(2.0) + std::exp(1.0));

  const Result<std::vector<TokenLogprob>> top = top_logprobs(logits, 3);

  ASSERT_TRUE(top.is_ok()) << top.status().to_string();
  ASSERT_EQ(top.value().size(), 3u);
  // The tie between ids 1 and 3 goes to the lower id.
  EXPECT_EQ(top.value()[0].id, 1);
  EXPECT_EQ(top.value()[1].id, 3);
  EXPECT_EQ(top.value()[2].id, 2);
  EXPECT_DOUBLE_EQ(top.value()[0].logprob, 2.0 - normalizer);
  EXPECT_DOUBLE_EQ(top.value()[2].logprob, 1.0 - normalizer);
}

TEST(TopLogprobs, StaysFiniteForLargeLogits) {
  const std::vector<float> logits = {1000.0f, 999.0f};

  const Result<std::vector<TokenLogprob>> top = top_logprobs(logits, 2);

  ASSERT_TRUE(top.is_ok()) << top.status().to_string();
  EXPECT_NEAR(top.value()[0].logprob, -std::log(1.0 + std::exp(-1.0)), 1e-12);
  EXPECT_NEAR(top.value()[1].logprob, -1.0 - std::log(1.0 + std::exp(-1.0)), 1e-12);
}

TEST(TopLogprobs, RejectsABadKAndNaN) {
  const std::vector<float> logits = {0.0f, 1.0f};
  EXPECT_EQ(top_logprobs(logits, 0).status().message(), "top_logprobs: k is 0 for 2 logits");
  EXPECT_EQ(top_logprobs(logits, 3).status().message(), "top_logprobs: k is 3 for 2 logits");
  const std::vector<float> nan = {0.0f, std::numeric_limits<float>::quiet_NaN()};
  EXPECT_EQ(top_logprobs(nan, 1).status().message(), "top_logprobs: the logits hold a NaN");
}

} // namespace
} // namespace cookillm
