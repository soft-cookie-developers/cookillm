#pragma once

// What every block of a Qwen4 step reads besides its weights: the step's rows, each a token of a
// sequence, the state slot each row's sequence owns, and the row's position. Rows that share a slot
// are one run of that sequence's consecutive tokens, in order.

#include "core/tensor_view.hpp"
#include "kernels/gated_delta_chunked.hpp"

#include <compare>
#include <cstdint>
#include <span>
#include <vector>

namespace cookillm::qwen4 {

// Rows [start, start + count) of a step: one run.
struct Run {
  std::int64_t start = 0;
  std::int64_t count = 0;
  friend auto operator<=>(const Run&, const Run&) = default;
};

// Runs of at least this many rows go to the kernels that take a whole run at once.
inline constexpr std::int64_t kLongRunTokens = kGatedDeltaChunkedMinTokens;

// The runs of at least kLongRunTokens rows in a step whose rows have `slots`, in order: each a
// stretch of rows with one slot.
std::vector<Run> find_long_runs(std::span<const std::int32_t> slots);

struct Step {
  std::int64_t n = 0;   // rows
  TensorView slots;     // I32 [n], on the device
  TensorView positions; // I32 [n], on the device
  // The runs of at least kLongRunTokens rows, in order. Unlike slots and positions these are host
  // values that shape the launches, so a recorded step replays only for steps with the same ones.
  std::span<const Run> long_runs;
};

} // namespace cookillm::qwen4
