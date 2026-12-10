#pragma once

// What every block of a Qwen4 decode step reads besides its weights: one new token per sequence,
// the state slot each sequence owns and the position of its new token.

#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm::qwen4 {

struct Step {
  std::int64_t n = 0;   // tokens, one per sequence
  TensorView slots;     // I32 [n], on the device
  TensorView positions; // I32 [n], on the device
};

} // namespace cookillm::qwen4
