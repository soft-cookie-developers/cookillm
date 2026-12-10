#include "runtime/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>

namespace cookillm {
namespace {

Status invalid(const std::string& what) {
  return Status(StatusCode::kInvalidArgument, "sampler: " + what);
}

} // namespace

Result<Sampler> Sampler::create(const SamplingParams& params) {
  if (!(params.temperature >= 0.0f)) {
    return invalid("temperature must be zero or positive");
  }
  if (!(params.top_p > 0.0f && params.top_p <= 1.0f)) {
    return invalid("top_p must be in (0, 1]");
  }
  if (params.top_k < 0) {
    return invalid("top_k must be zero or positive");
  }
  if (!(params.frequency_penalty >= -2.0f && params.frequency_penalty <= 2.0f)) {
    return invalid("frequency_penalty must be in [-2, 2]");
  }
  if (!(params.presence_penalty >= -2.0f && params.presence_penalty <= 2.0f)) {
    return invalid("presence_penalty must be in [-2, 2]");
  }
  return Sampler(params);
}

Result<std::int32_t> Sampler::sample(std::span<const float> logits) {
  if (logits.empty()) {
    return invalid("no logits");
  }
  if (std::any_of(logits.begin(), logits.end(), [](float v) { return std::isnan(v); })) {
    return invalid("the logits hold a NaN");
  }
  if (!penalized()) {
    return choose(logits);
  }
  penalized_.assign(logits.begin(), logits.end());
  for (const auto& [token, count] : chosen_) {
    float& logit = penalized_[static_cast<std::size_t>(token)];
    logit -= params_.frequency_penalty * static_cast<float>(count);
    logit -= params_.presence_penalty;
  }
  std::int32_t token = 0;
  COOKILLM_ASSIGN_OR_RETURN(token, choose(penalized_));
  ++chosen_[token];
  return token;
}

Result<std::int32_t> Sampler::choose(std::span<const float> logits) {
  if (greedy()) {
    return static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) -
                                     logits.begin());
  }

  // Probabilities of logits / temperature, in double so the cumulative sums below are exact
  // enough that the cut does not depend on summation order.
  const double temperature = params_.temperature;
  const double top = *std::max_element(logits.begin(), logits.end()) / temperature;
  probs_.resize(logits.size());
  double total = 0.0;
  for (std::size_t i = 0; i < logits.size(); ++i) {
    probs_[i] = std::exp(logits[i] / temperature - top);
    total += probs_[i];
  }
  order_.resize(logits.size());
  std::iota(order_.begin(), order_.end(), 0);
  std::sort(order_.begin(), order_.end(), [&](std::int32_t a, std::int32_t b) {
    return probs_[static_cast<std::size_t>(a)] < probs_[static_cast<std::size_t>(b)];
  });

  // Top-k: the first kept token in ascending order is the k-th most probable, or an earlier one of
  // the same probability.
  std::size_t first = 0;
  const auto prob_at = [&](std::size_t i) { return probs_[static_cast<std::size_t>(order_[i])]; };
  if (params_.top_k > 0 && static_cast<std::size_t>(params_.top_k) < order_.size()) {
    first = order_.size() - static_cast<std::size_t>(params_.top_k);
    while (first > 0 && prob_at(first - 1) == prob_at(first)) {
      --first;
    }
    total = 0.0;
    for (std::size_t i = first; i < order_.size(); ++i) {
      total += prob_at(i);
    }
  }
  // Top-p over what top-k kept: everything before the first kept token has a cumulative
  // probability of at most 1 - top_p.
  if (params_.top_p < 1.0f) {
    const double cut = (1.0 - static_cast<double>(params_.top_p)) * total;
    double cumulative = 0.0;
    while (first + 1 < order_.size()) {
      cumulative += prob_at(first);
      if (cumulative > cut) {
        break;
      }
      ++first;
    }
  }
  double kept = 0.0;
  for (std::size_t i = first; i < order_.size(); ++i) {
    kept += probs_[static_cast<std::size_t>(order_[i])];
  }
  // Walk from the most probable down, so that rounding in the draw lands on a kept token.
  double draw = std::uniform_real_distribution<double>(0.0, kept)(generator_);
  for (std::size_t i = order_.size(); i-- > first;) {
    draw -= probs_[static_cast<std::size_t>(order_[i])];
    if (draw < 0.0) {
      return order_[i];
    }
  }
  return order_[first];
}

} // namespace cookillm
