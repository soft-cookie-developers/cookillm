#pragma once

// Rotary position embeddings as Qwen3.5 applies them: partial (only the first rotary_dim values of
// each head rotate), NeoX pairing (value i pairs with value i + rotary_dim / 2), and multimodal
// positions where each frequency takes its position from one of three axes.

#include "core/backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <array>
#include <cstdint>

namespace cookillm {

struct RopeParams {
  int rotary_dim = 0;
  double theta = 0.0;
  // Frequencies per position axis (temporal, height, width), interleaved: frequency j takes axis
  // j % 3 while that axis has frequencies left, and the temporal axis otherwise. All zero means
  // plain rotary embeddings on the temporal axis.
  std::array<int, 3> mrope_section{};
};

// The per-frequency values a rotation needs, computed once on the host.
struct RopeTable {
  static constexpr int kMaxPairs = 128;
  int pairs = 0;
  // inv_freq[j] = 1 / theta^(2j / rotary_dim) in float32, the value transformers computes.
  std::array<float, kMaxPairs> inv_freq{};
  // Which position axis frequency j reads.
  std::array<std::uint8_t, kMaxPairs> axis{};
};

// Fails for a rotary_dim that is odd, not positive or above 2 * kMaxPairs, a theta that is not
// positive, or sections that do not add up to rotary_dim / 2.
Result<RopeTable> make_rope_table(const RopeParams& params);

// Rotates the first 2 * table.pairs values of every head of x in place. For pair j of a token at
// positions p (one per axis), with angle = p[axis[j]] * inv_freq[j] in float32:
//
//   x[j]         = x[j] * cos(angle) - x[j + pairs] * sin(angle)
//   x[j + pairs] = x[j + pairs] * cos(angle) + x[j] * sin(angle)
//
// computed in float32 and rounded to bf16 once.
//
//   x          BF16 [tokens, heads, head_dim], values within a head adjacent, heads and tokens
//              may be spaced apart
//   positions  I32 [tokens, 3], contiguous
Status apply_rope(Backend& backend, const TensorView& x, const TensorView& positions,
                  const RopeTable& table);

} // namespace cookillm
