#pragma once

// Pieces shared by the layer checks that hold each stage to its own rounding plus the error its
// inputs carry.

#include "core/status.hpp"
#include "io/checkpoint.hpp"
#include "support/npy.hpp"

#include <cstddef>
#include <span>
#include <string>
#include <vector>

namespace cookillm::testing {

// The unit roundoff of float32, 2^-24.
inline constexpr double kF32Roundoff = 1.0 / 16777216.0;

double rms(std::span<const float> values);

// `value` rounded to the nearest bf16.
float round_bf16(double value);

// The first `count` values of a reference.
std::span<const float> first(const NpyF32& ref, std::size_t count);

// The BF16 checkpoint tensor `name` as float32 values.
Result<std::vector<float>> bf16_tensor_values(const ShardedCheckpoint& checkpoint,
                                              const std::string& name);

// |W| of the int4 layer `name` (without the .weight_packed suffix), dequantized on the host to
// float32 [out_features, in_features].
Result<std::vector<float>> abs_int4_weight(const ShardedCheckpoint& checkpoint,
                                           const std::string& name);

// Bounds for a linear layer whose input already differs from the reference's: per output, one
// bf16 step plus the int4_linear slack, plus sum_i |W[j][i]| |in_got[i] - in_want[i]| over the
// inputs that differ, row by row of [tokens, inputs]. w_abs is |W| [outputs, inputs].
std::vector<double> carried_linear_bounds(std::span<const float> want, std::span<const float> w_abs,
                                          std::span<const float> in_got,
                                          std::span<const float> in_want, std::size_t inputs);

} // namespace cookillm::testing
