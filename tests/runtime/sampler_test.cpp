#include "runtime/sampler.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <span>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

Sampler make(float temperature, float top_p, std::uint64_t seed = 1) {
  return Sampler::create(SamplingParams{temperature, top_p, seed}).value();
}

// Logits whose softmax at temperature 1 is `probs`.
std::vector<float> logits_of(const std::vector<double>& probs) {
  std::vector<float> logits;
  for (const double p : probs) {
    logits.push_back(static_cast<float>(std::log(p)));
  }
  return logits;
}

std::map<std::int32_t, int> counts(Sampler& sampler, const std::vector<float>& logits, int draws) {
  std::map<std::int32_t, int> seen;
  for (int i = 0; i < draws; ++i) {
    ++seen[sampler.sample(logits).value()];
  }
  return seen;
}

TEST(Sampler, GreedyTakesTheFirstLargestLogit) {
  Sampler sampler = make(0.0f, 1.0f);
  EXPECT_TRUE(sampler.greedy());
  const std::vector<float> logits = {1.0f, 3.0f, -std::numeric_limits<float>::infinity(), 3.0f};
  EXPECT_EQ(sampler.sample(logits).value(), 1);
  // Below vLLM's threshold the temperature counts as zero.
  Sampler nearly = make(1e-6f, 0.5f);
  EXPECT_TRUE(nearly.greedy());
  EXPECT_EQ(nearly.sample(logits).value(), 1);
}

TEST(Sampler, RejectsBadParametersAndLogits) {
  EXPECT_EQ(Sampler::create({-1.0f, 1.0f, 0}).status().message(),
            "sampler: temperature must be zero or positive");
  EXPECT_EQ(Sampler::create({1.0f, 0.0f, 0}).status().message(),
            "sampler: top_p must be in (0, 1]");
  EXPECT_EQ(Sampler::create({1.0f, 1.5f, 0}).status().message(),
            "sampler: top_p must be in (0, 1]");
  Sampler sampler = make(1.0f, 1.0f);
  const std::vector<float> nan = {0.0f, std::numeric_limits<float>::quiet_NaN()};
  EXPECT_EQ(sampler.sample(nan).status().message(), "sampler: the logits hold a NaN");
  EXPECT_EQ(sampler.sample({}).status().message(), "sampler: no logits");
}

TEST(Sampler, TopPDropsTheTailAsVllmDoes) {
  // Ascending: 0.05, 0.15, 0.3, 0.5, with cumulative sums 0.05, 0.2, 0.5, 1. With top_p 0.79 the
  // cut 1 - p is 0.21: the first two are at most that and dropped. With top_p 0.82 the cut is 0.18
  // and only the first goes.
  const std::vector<float> logits = logits_of({0.3, 0.05, 0.5, 0.15});
  Sampler tight = make(1.0f, 0.79f);
  const auto kept = counts(tight, logits, 2000);
  EXPECT_EQ(kept.size(), 2u);
  EXPECT_TRUE(kept.count(0) && kept.count(2));
  Sampler looser = make(1.0f, 0.82f);
  const auto more = counts(looser, logits, 2000);
  EXPECT_EQ(more.size(), 3u);
  EXPECT_FALSE(more.count(1));
  // The most probable token always stays, however small top_p is.
  Sampler smallest = make(1.0f, 1e-6f);
  EXPECT_EQ(counts(smallest, logits, 200), (std::map<std::int32_t, int>{{2, 200}}));
}

TEST(Sampler, TopKKeepsTheMostProbableThenTopPCutsWhatIsLeft) {
  const std::vector<float> logits = logits_of({0.3, 0.05, 0.5, 0.15});
  Sampler two = Sampler::create({1.0f, 1.0f, 1, 2}).value();
  const auto kept = counts(two, logits, 2000);
  EXPECT_EQ(kept.size(), 2u);
  EXPECT_TRUE(kept.count(0) && kept.count(2));
  // Top-p sees the top-k tokens renormalized: 0.3 / 0.8 = 0.375 and 0.625. A cut of 1 - 0.6 = 0.4
  // drops the first; over all four tokens (cumulative 0.5 there) it would have kept it.
  Sampler both = Sampler::create({1.0f, 0.6f, 1, 2}).value();
  EXPECT_EQ(counts(both, logits, 200), (std::map<std::int32_t, int>{{2, 200}}));
  // A tie with the k-th most probable token is kept, as vLLM's threshold keeps it.
  const std::vector<float> tied = logits_of({0.4, 0.2, 0.2, 0.2});
  Sampler tie = Sampler::create({1.0f, 1.0f, 1, 2}).value();
  EXPECT_EQ(counts(tie, tied, 4000).size(), 4u);
  EXPECT_EQ(Sampler::create({1.0f, 1.0f, 0, -1}).status().message(),
            "sampler: top_k must be zero or positive");
}

TEST(Sampler, PenalizesTheTokensItChose) {
  SamplingParams params;
  params.frequency_penalty = 0.5f;
  Sampler frequency = Sampler::create(params).value();
  // Token 0 leads by 1.2, less 0.5 per time chosen: 1.2, 0.7, 0.2 beat token 1's 0, then -0.3
  // loses to it; after one choice token 1 is at -0.5, below token 0's -0.3, and so on.
  const std::vector<float> logits = {1.2f, 0.0f, -5.0f};
  std::vector<std::int32_t> chosen;
  for (int i = 0; i < 6; ++i) {
    chosen.push_back(frequency.sample(logits).value());
  }
  EXPECT_EQ(chosen, (std::vector<std::int32_t>{0, 0, 0, 1, 0, 1}));

  params.frequency_penalty = 0.0f;
  params.presence_penalty = 1.0f;
  Sampler presence = Sampler::create(params).value();
  // Presence charges once however often a token comes: token 0 drops to 0.2 and token 1, once
  // chosen, to -0.5, so token 0 wins from then on.
  const std::vector<float> close = {1.2f, 0.5f};
  chosen.clear();
  for (int i = 0; i < 4; ++i) {
    chosen.push_back(presence.sample(close).value());
  }
  EXPECT_EQ(chosen, (std::vector<std::int32_t>{0, 1, 0, 0}));

  params.presence_penalty = 2.5f;
  EXPECT_EQ(Sampler::create(params).status().message(),
            "sampler: presence_penalty must be in [-2, 2]");
}

TEST(Sampler, DrawsInProportionAfterTemperature) {
  // At temperature 2 the probabilities of {0.6, 0.3, 0.1} become proportional to their square
  // roots.
  const std::vector<double> probs = {0.6, 0.3, 0.1};
  Sampler sampler = make(2.0f, 1.0f, 7);
  constexpr int kDraws = 40000;
  const auto seen = counts(sampler, logits_of(probs), kDraws);
  double total = 0.0;
  for (const double p : probs) {
    total += std::sqrt(p);
  }
  for (std::size_t i = 0; i < probs.size(); ++i) {
    const double expected = std::sqrt(probs[i]) / total;
    const double sd = std::sqrt(expected * (1 - expected) / kDraws);
    const auto it = seen.find(static_cast<std::int32_t>(i));
    const double got = it == seen.end() ? 0.0 : static_cast<double>(it->second) / kDraws;
    EXPECT_NEAR(got, expected, 5 * sd) << i;
  }
}

TEST(Sampler, GreedyWithADraftTakesTheLargestLogit) {
  const std::vector<float> logits = {0.1f, 2.0f, 0.5f};
  Sampler sampler = make(0.0f, 1.0f);
  EXPECT_EQ(sampler.sample_with_draft(logits, 1).value(), 1);
  EXPECT_EQ(sampler.sample_with_draft(logits, 2).value(), 1);
  EXPECT_EQ(sampler.sample_with_draft(logits, -1).value(), 1);
}

TEST(Sampler, DraftedDrawsKeepTheDistribution) {
  // Whatever the draft, the token returned is distributed as a plain draw: the draft is kept with
  // its probability, and a rejected one is drawn from the others in proportion.
  const std::vector<double> probs = {0.5, 0.3, 0.15, 0.05};
  constexpr int kDraws = 40000;
  for (const std::int32_t draft : {0, 2, 3}) {
    Sampler sampler = make(1.0f, 1.0f, 11 + static_cast<std::uint64_t>(draft));
    const std::vector<float> logits = logits_of(probs);
    std::map<std::int32_t, int> seen;
    for (int i = 0; i < kDraws; ++i) {
      ++seen[sampler.sample_with_draft(logits, draft).value()];
    }
    for (std::size_t t = 0; t < probs.size(); ++t) {
      const double sd = std::sqrt(probs[t] * (1 - probs[t]) / kDraws);
      const auto it = seen.find(static_cast<std::int32_t>(t));
      const double got = it == seen.end() ? 0.0 : static_cast<double>(it->second) / kDraws;
      EXPECT_NEAR(got, probs[t], 5 * sd) << "draft " << draft << ", token " << t;
    }
  }
}

TEST(Sampler, RepeatsItsDrawsForOneSeed) {
  const std::vector<float> logits = logits_of({0.25, 0.25, 0.25, 0.25});
  Sampler a = make(1.0f, 1.0f, 42);
  Sampler b = make(1.0f, 1.0f, 42);
  Sampler c = make(1.0f, 1.0f, 43);
  std::vector<std::int32_t> from_a, from_b, from_c;
  for (int i = 0; i < 64; ++i) {
    from_a.push_back(a.sample(logits).value());
    from_b.push_back(b.sample(logits).value());
    from_c.push_back(c.sample(logits).value());
  }
  EXPECT_EQ(from_a, from_b);
  EXPECT_NE(from_a, from_c);
}

// The sampler as it was before #75, which fully sorted the vocabulary: the reference the partial
// ordering must reproduce draw for draw when no two probabilities are equal.
class SortingReference {
public:
  explicit SortingReference(const SamplingParams& params)
      : params_(params), generator_(params.seed) {}

  std::int32_t choose(std::span<const float> logits, std::int32_t draft) {
    const double temperature = params_.temperature;
    const double top = *std::max_element(logits.begin(), logits.end()) / temperature;
    std::vector<double> probs(logits.size());
    double total = 0.0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
      probs[i] = std::exp(logits[i] / temperature - top);
      total += probs[i];
    }
    std::vector<std::int32_t> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](std::int32_t a, std::int32_t b) {
      return probs[static_cast<std::size_t>(a)] < probs[static_cast<std::size_t>(b)];
    });
    std::size_t first = 0;
    const auto prob_at = [&](std::size_t i) { return probs[static_cast<std::size_t>(order[i])]; };
    if (params_.top_k > 0 && static_cast<std::size_t>(params_.top_k) < order.size()) {
      first = order.size() - static_cast<std::size_t>(params_.top_k);
      while (first > 0 && prob_at(first - 1) == prob_at(first)) {
        --first;
      }
      total = 0.0;
      for (std::size_t i = first; i < order.size(); ++i) {
        total += prob_at(i);
      }
    }
    if (params_.top_p < 1.0f) {
      const double cut = (1.0 - static_cast<double>(params_.top_p)) * total;
      double cumulative = 0.0;
      while (first + 1 < order.size()) {
        cumulative += prob_at(first);
        if (cumulative > cut) {
          break;
        }
        ++first;
      }
    }
    double kept = 0.0;
    for (std::size_t i = first; i < order.size(); ++i) {
      kept += prob_at(i);
    }
    double left_out = 0.0;
    if (draft >= 0) {
      const auto at =
          std::find(order.begin() + static_cast<std::ptrdiff_t>(first), order.end(), draft);
      if (at != order.end()) {
        const double p = probs[static_cast<std::size_t>(draft)];
        if (std::uniform_real_distribution<double>(0.0, kept)(generator_) < p || kept - p <= 0.0) {
          return draft;
        }
        left_out = p;
      }
    }
    double draw = std::uniform_real_distribution<double>(0.0, kept - left_out)(generator_);
    std::int32_t last = -1;
    for (std::size_t i = order.size(); i-- > first;) {
      if (left_out > 0.0 && order[i] == draft) {
        continue;
      }
      last = order[i];
      draw -= prob_at(i);
      if (draw < 0.0) {
        return order[i];
      }
    }
    return last;
  }

private:
  SamplingParams params_;
  std::mt19937_64 generator_;
};

TEST(Sampler, OrdersOnlyTheHeadAndDrawsAsAFullSortDid) {
  // A vocabulary of the model's size with distinct logits spread like a model's, every profile
  // the engine serves, with and without drafts: each draw equals the full sort's.
  constexpr std::size_t kVocab = 248320;
  std::mt19937 rng(5);
  std::normal_distribution<float> normal(0.0f, 2.5f);
  struct Profile {
    float temperature, top_p;
    int top_k;
  };
  const Profile profiles[] = {{1.0f, 0.95f, 20}, {0.7f, 0.8f, 20}, {1.0f, 1.0f, 20},
                              {0.6f, 0.9f, 50},  {1.0f, 0.95f, 0}, {1.0f, 1.0f, 0},
                              {1.5f, 0.5f, 0},   {1.0f, 0.95f, 1}};
  for (const Profile& profile : profiles) {
    SamplingParams params;
    params.temperature = profile.temperature;
    params.top_p = profile.top_p;
    params.top_k = profile.top_k;
    params.seed = 99;
    Sampler sampler = Sampler::create(params).value();
    SortingReference reference(params);
    for (int row = 0; row < 24; ++row) {
      std::vector<float> logits(kVocab);
      for (float& logit : logits) {
        logit = normal(rng);
      }
      // A peaked row now and then, as after a confident token.
      if (row % 3 == 0) {
        logits[static_cast<std::size_t>(row) * 7] += 12.0f;
      }
      // No draft, the most probable token, or one from the middle of the head.
      std::int32_t draft = -1;
      if (row % 3 == 1) {
        draft = static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) -
                                          logits.begin());
      } else if (row % 3 == 2) {
        std::vector<float> sorted = logits;
        std::nth_element(sorted.begin(), sorted.begin() + 5, sorted.end(), std::greater<>());
        draft = static_cast<std::int32_t>(std::find(logits.begin(), logits.end(), sorted[5]) -
                                          logits.begin());
      }
      EXPECT_EQ(sampler.sample_with_draft(logits, draft).value(), reference.choose(logits, draft))
          << "temperature " << profile.temperature << ", top_p " << profile.top_p << ", top_k "
          << profile.top_k << ", row " << row;
    }
  }
}

TEST(Sampler, BreaksTiesByTokenId) {
  // Four equal tokens and top-k 2: the two of lowest id are the head, and the others, as probable
  // as the second, stay with it.
  const std::vector<float> logits = {0.0f, 1.0f, 1.0f, 1.0f, 1.0f};
  SamplingParams params;
  params.temperature = 1.0f;
  params.top_k = 2;
  params.seed = 3;
  Sampler sampler = Sampler::create(params).value();
  std::map<std::int32_t, int> seen;
  for (int i = 0; i < 4000; ++i) {
    ++seen[sampler.sample(logits).value()];
  }
  EXPECT_EQ(seen.count(0), 0u);
  for (const std::int32_t token : {1, 2, 3, 4}) {
    EXPECT_GT(seen[token], 800) << token;
  }
}

} // namespace
} // namespace cookillm
