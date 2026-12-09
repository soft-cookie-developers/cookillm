#include "runtime/logprobs.hpp"

#include <algorithm>
#include <cmath>
#include <string>

namespace cookillm {

Result<std::vector<TokenLogprob>> top_logprobs(std::span<const float> logits, int k) {
  if (k < 1 || static_cast<std::size_t>(k) > logits.size()) {
    return Status(StatusCode::kInvalidArgument, "top_logprobs: k is " + std::to_string(k) +
                                                    " for " + std::to_string(logits.size()) +
                                                    " logits");
  }
  double largest = -INFINITY;
  for (const float logit : logits) {
    if (std::isnan(logit)) {
      return Status(StatusCode::kInvalidArgument, "top_logprobs: the logits hold a NaN");
    }
    largest = std::max(largest, static_cast<double>(logit));
  }
  double sum = 0.0;
  for (const float logit : logits) {
    sum += std::exp(static_cast<double>(logit) - largest);
  }
  const double log_normalizer = largest + std::log(sum);

  std::vector<TokenLogprob> all(logits.size());
  for (std::size_t i = 0; i < logits.size(); ++i) {
    all[i] = {static_cast<std::int32_t>(i), static_cast<double>(logits[i]) - log_normalizer};
  }
  const auto more_probable = [](const TokenLogprob& a, const TokenLogprob& b) {
    return a.logprob != b.logprob ? a.logprob > b.logprob : a.id < b.id;
  };
  std::partial_sort(all.begin(), all.begin() + k, all.end(), more_probable);
  all.resize(static_cast<std::size_t>(k));
  return all;
}

Result<PositionScore> score_position(std::span<const float> logits, std::int32_t next) {
  if (next < 0 || static_cast<std::size_t>(next) >= logits.size()) {
    return Status(StatusCode::kInvalidArgument, "score_position: token " + std::to_string(next) +
                                                    " is outside " + std::to_string(logits.size()) +
                                                    " logits");
  }
  PositionScore score;
  float largest = -INFINITY;
  for (std::size_t i = 0; i < logits.size(); ++i) {
    if (std::isnan(logits[i])) {
      return Status(StatusCode::kInvalidArgument, "score_position: the logits hold a NaN");
    }
    if (logits[i] > largest) {
      largest = logits[i];
      score.top1 = static_cast<std::int32_t>(i);
    }
  }
  double sum = 0.0;
  for (const float logit : logits) {
    sum += std::exp(static_cast<double>(logit) - largest);
  }
  score.logprob =
      static_cast<double>(logits[static_cast<std::size_t>(next)]) - largest - std::log(sum);
  return score;
}

} // namespace cookillm
