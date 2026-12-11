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

Result<std::span<const float>> Sampler::penalize(std::span<const float> logits) {
  if (logits.empty()) {
    return invalid("no logits");
  }
  if (std::any_of(logits.begin(), logits.end(), [](float v) { return std::isnan(v); })) {
    return invalid("the logits hold a NaN");
  }
  if (!penalized()) {
    return logits;
  }
  penalized_.assign(logits.begin(), logits.end());
  for (const auto& [token, count] : chosen_) {
    float& logit = penalized_[static_cast<std::size_t>(token)];
    logit -= params_.frequency_penalty * static_cast<float>(count);
    logit -= params_.presence_penalty;
  }
  return std::span<const float>(penalized_);
}

Result<std::int32_t> Sampler::sample(std::span<const float> logits) {
  return sample_with_draft(logits, -1);
}

Result<std::int32_t> Sampler::sample_with_draft(std::span<const float> logits, std::int32_t draft) {
  std::span<const float> scored;
  COOKILLM_ASSIGN_OR_RETURN(scored, penalize(logits));
  if (draft >= static_cast<std::int32_t>(scored.size())) {
    return invalid("the draft " + std::to_string(draft) + " is outside the vocabulary");
  }
  std::int32_t token = 0;
  COOKILLM_ASSIGN_OR_RETURN(token, choose(scored, draft));
  if (penalized()) {
    ++chosen_[token];
  }
  return token;
}

Result<std::int32_t> Sampler::choose(std::span<const float> logits, std::int32_t draft) {
  if (greedy()) {
    return static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) -
                                     logits.begin());
  }

  // Probabilities of logits / temperature, in double so the cumulative sums below are exact
  // enough that the cut does not depend on summation order.
  const double temperature = params_.temperature;
  const double top = *std::max_element(logits.begin(), logits.end()) / temperature;
  const std::size_t vocab = logits.size();
  probs_.resize(vocab);
  double total = 0.0;
  for (std::size_t i = 0; i < vocab; ++i) {
    probs_[i] = std::exp(logits[i] / temperature - top);
    total += probs_[i];
  }

  // order_ holds the tokens most probable first, ties by token id; only its first `ordered`
  // entries are in that order, and the rest are each no more probable than any of those. The cuts
  // and the draw read the head of the distribution, so only the head is ever ordered.
  order_.resize(vocab);
  std::iota(order_.begin(), order_.end(), 0);
  std::size_t ordered = 0;
  const auto more_probable = [&](std::int32_t a, std::int32_t b) {
    const double pa = probs_[static_cast<std::size_t>(a)];
    const double pb = probs_[static_cast<std::size_t>(b)];
    return pa > pb || (pa == pb && a < b);
  };
  const auto order_to = [&](std::size_t n) {
    n = std::min(n, vocab);
    if (n > ordered) {
      std::partial_sort(order_.begin() + static_cast<std::ptrdiff_t>(ordered),
                        order_.begin() + static_cast<std::ptrdiff_t>(n), order_.end(),
                        more_probable);
      ordered = n;
    }
  };
  const auto prob_at = [&](std::size_t i) { return probs_[static_cast<std::size_t>(order_[i])]; };
  // A longer head to order when the one ordered so far runs out.
  const auto grow = [&]() { order_to(std::max<std::size_t>(64, ordered * 8)); };

  // The kept tokens are order_[0, kept_count).
  std::size_t kept_count = vocab;
  // Top-k: the k most probable, and every token as probable as the k-th.
  if (params_.top_k > 0 && static_cast<std::size_t>(params_.top_k) < vocab) {
    const auto k = static_cast<std::size_t>(params_.top_k);
    order_to(k);
    const double kth = prob_at(k - 1);
    kept_count = static_cast<std::size_t>(
        std::count_if(probs_.begin(), probs_.end(), [&](double p) { return p >= kth; }));
    order_to(kept_count);
    total = 0.0;
    for (std::size_t i = kept_count; i-- > 0;) {
      total += prob_at(i);
    }
  }
  // Top-p over what top-k kept: in ascending order of probability, every token whose cumulative
  // probability, its own included, is at most 1 - top_p of the kept mass is dropped, the most
  // probable never.
  if (params_.top_p < 1.0f) {
    const double cut = (1.0 - static_cast<double>(params_.top_p)) * total;
    if (kept_count < vocab) {
      double cumulative = 0.0;
      while (kept_count > 1) {
        cumulative += prob_at(kept_count - 1);
        if (cumulative > cut) {
          break;
        }
        --kept_count;
      }
    } else {
      // Every token is still kept: grow the head from the most probable until what lies past it
      // is at most the cut.
      double head = 0.0;
      std::size_t n = 0;
      while (n < vocab) {
        if (n == ordered) {
          grow();
        }
        head += prob_at(n);
        ++n;
        if (total - head <= cut) {
          break;
        }
      }
      kept_count = n;
    }
  }
  // The kept mass, summed from the least probable kept token up when the cuts left a head.
  double kept = total;
  if (kept_count < vocab) {
    kept = 0.0;
    for (std::size_t i = kept_count; i-- > 0;) {
      kept += prob_at(i);
    }
  }
  // A draft keeps its place with its probability among the kept tokens; past that, the draw below
  // leaves it out.
  double left_out = 0.0;
  if (draft >= 0) {
    const double p = probs_[static_cast<std::size_t>(draft)];
    bool inside = kept_count == vocab;
    if (!inside) {
      inside = more_probable(draft, order_[kept_count - 1]) || draft == order_[kept_count - 1];
    }
    if (inside) {
      if (std::uniform_real_distribution<double>(0.0, kept)(generator_) < p || kept - p <= 0.0) {
        return draft;
      }
      left_out = p;
    }
  }
  // Walk from the most probable down, so that rounding in the draw lands on a kept token.
  double draw = std::uniform_real_distribution<double>(0.0, kept - left_out)(generator_);
  std::int32_t last = -1;
  for (std::size_t i = 0; i < kept_count; ++i) {
    if (i == ordered) {
      grow();
    }
    if (left_out > 0.0 && order_[i] == draft) {
      continue;
    }
    last = order_[i];
    draw -= prob_at(i);
    if (draw < 0.0) {
      return order_[i];
    }
  }
  return last;
}

} // namespace cookillm
