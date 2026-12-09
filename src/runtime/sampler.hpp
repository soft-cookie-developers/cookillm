#pragma once

// Choosing the next token from one row of logits, on the host, with vLLM's sampling semantics for
// temperature, top-k and top-p.

#include "core/status.hpp"

#include <cstdint>
#include <random>
#include <span>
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
};

class Sampler {
public:
  // kInvalidArgument for a negative temperature or top_k, or a top_p outside (0, 1].
  static Result<Sampler> create(const SamplingParams& params);

  bool greedy() const { return params_.temperature < kGreedyBelow; }

  // The next token for `logits` (float32 [vocab]):
  //   greedy  the first index of the largest logit
  //   else    logits / temperature, then vLLM's top-k: every token less probable than the k-th
  //           most probable is dropped; then its top-p over what is left, renormalized: in
  //           ascending order of probability, every token whose cumulative probability, its own
  //           included, is at most 1 - top_p is dropped, the most probable never; then a draw
  //           from what is left, renormalized.
  // kInvalidArgument when the logits hold a NaN or are empty.
  Result<std::int32_t> sample(std::span<const float> logits);

  static constexpr float kGreedyBelow = 1e-5f;

private:
  explicit Sampler(const SamplingParams& params) : params_(params), generator_(params.seed) {}

  SamplingParams params_;
  std::mt19937_64 generator_;
  std::vector<std::int32_t> order_;
  std::vector<double> probs_;
};

} // namespace cookillm
