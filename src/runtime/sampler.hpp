#pragma once

// Choosing the next token from one row of logits, on the host, with vLLM's sampling semantics for
// the frequency and presence penalties, temperature, top-k and top-p.

#include "core/status.hpp"

#include <cstdint>
#include <random>
#include <span>
#include <unordered_map>
#include <vector>

namespace cookillm {

struct SamplingParams {
  // Below 1e-5, as in vLLM, the sampler is greedy and ignores top_p and the seed.
  float temperature = 0.0f;
  // The nucleus: in (0, 1], where 1 keeps every token.
  float top_p = 1.0f;
  std::uint64_t seed = 0;
  // The most probable tokens kept, ties with the last included; 0 keeps every token.
  int top_k = 0;
  // Each in [-2, 2]: subtracted from a token's logit once per time the sampler has chosen it
  // (frequency), and once if it has chosen it at all (presence). Only the tokens this sampler
  // chose count, not the prompt's, as in vLLM and OpenAI's API.
  float frequency_penalty = 0.0f;
  float presence_penalty = 0.0f;
};

class Sampler {
public:
  // kInvalidArgument for a negative temperature or top_k, a top_p outside (0, 1], or a penalty
  // outside [-2, 2].
  static Result<Sampler> create(const SamplingParams& params);

  bool greedy() const { return params_.temperature < kGreedyBelow; }

  // The next token for `logits` (float32 [vocab]), which the sampler then counts as chosen. First
  // the penalties, as vLLM applies them: logit - frequency * count, then - presence where the
  // count is not zero. Then:
  //   greedy  the first index of the largest logit
  //   else    logits / temperature, then vLLM's top-k: every token less probable than the k-th
  //           most probable is dropped; then its top-p over what is left, renormalized: in
  //           ascending order of probability, every token whose cumulative probability, its own
  //           included, is at most 1 - top_p is dropped, the most probable never; then a draw
  //           from what is left, renormalized.
  // kInvalidArgument when the logits hold a NaN or are empty.
  Result<std::int32_t> sample(std::span<const float> logits);

  // sample() for a position where a draft (a speculative guess, model/qwen4/mtp.hpp) proposed
  // `draft`: the token returned is `draft` exactly when the guess is kept, and its distribution is
  // sample()'s. Greedy, the largest logit as sample() picks it. Else the standard speculative rule
  // for a draft that proposes one token outright: `draft` is kept with its probability p under
  // sample()'s distribution, and otherwise a token is drawn from that distribution without `draft`,
  // renormalized, which together give every token its probability under sample().
  Result<std::int32_t> sample_with_draft(std::span<const float> logits, std::int32_t draft);

  static constexpr float kGreedyBelow = 1e-5f;

private:
  explicit Sampler(const SamplingParams& params) : params_(params), generator_(params.seed) {}

  SamplingParams params_;
  std::mt19937_64 generator_;
  bool penalized() const {
    return params_.frequency_penalty != 0.0f || params_.presence_penalty != 0.0f;
  }
  // `logits` choosing among the tokens, the penalties applied; with a draft as sample_with_draft.
  Result<std::int32_t> choose(std::span<const float> logits, std::int32_t draft = -1);
  // The penalties applied to `logits`, or `logits` as they are without penalties.
  Result<std::span<const float>> penalize(std::span<const float> logits);

  std::vector<std::int32_t> order_;
  std::vector<double> probs_;
  std::unordered_map<std::int32_t, int> chosen_; // times each token was chosen, with penalties
  std::vector<float> penalized_;
};

} // namespace cookillm
