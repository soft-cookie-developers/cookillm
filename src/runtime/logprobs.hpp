#pragma once

// Log probabilities from one row of logits, as vLLM reports them: the log softmax of the raw
// logits, before any temperature.

#include "core/status.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace cookillm {

struct TokenLogprob {
  std::int32_t id = 0;
  double logprob = 0.0;
};

// The `k` most probable tokens of `logits` (float32 [vocab]), most probable first, ties in order
// of id. The log softmax is computed in double. kInvalidArgument when k is not in [1, vocab] or
// the logits hold a NaN.
Result<std::vector<TokenLogprob>> top_logprobs(std::span<const float> logits, int k);

} // namespace cookillm
