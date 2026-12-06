#pragma once

// Comparing computed values against a reference within a tolerance, with enough numbers in the
// result to see how far off a failure is.

#include <cstddef>
#include <span>
#include <string>

namespace cookillm::testing {

// One bf16 step at `value`: the spacing of bf16 values in the binade of |value|, 2^(e - 7) for
// |value| in [2^e, 2^(e + 1)). Zero and subnormals take the step of the smallest normal binade.
double bf16_step(float value);

struct CloseStats {
  std::size_t count = 0;
  // Elements outside |got - want| <= relative * |want| + absolute.
  std::size_t violations = 0;
  std::size_t first_violation = 0;
  double max_abs_error = 0.0;
  double reference_rms = 0.0;
  double absolute = 0.0;

  std::string to_string() const;
};

// One named check of a layer stage.
struct StageCheck {
  std::string stage;
  CloseStats stats;
};

// Each element must satisfy |got - want| <= bounds[i], for bounds worked out from how the error of
// earlier stages carries into this one.
CloseStats compare_within(std::span<const float> got, std::span<const float> want,
                          std::span<const double> bounds);

// Each element must satisfy |got - want| <= relative * |want| + absolute_of_rms * rms(want).
// The rms term gives elements near zero, where a relative bound means nothing, the same slack as
// a typical element.
CloseStats compare_close(std::span<const float> got, std::span<const float> want, double relative,
                         double absolute_of_rms);

// For a bf16 result of a long float32 sum, against a reference that rounded its own sum to bf16:
// each element must be within one bf16 step of `want` (in the binade of `want`) plus
// absolute_of_rms * rms(want), the error summing in another order leaves at the scale of the row.
CloseStats compare_bf16_sum(std::span<const float> got, std::span<const float> want,
                            double absolute_of_rms);

// For out = bf16(x + y) where y is itself such a sum: within one bf16 step of `want` (the
// reference out) plus the error y may carry against `y_want`, one step of y_want plus
// absolute_of_rms * rms(y_want). Where x and y cancel to near zero, y's error stays absolute,
// which a step of the small result cannot measure.
CloseStats compare_residual_sum(std::span<const float> got, std::span<const float> want,
                                std::span<const float> y_want, double absolute_of_rms);

struct StepStats {
  std::size_t count = 0;
  // Elements more than the allowed number of steps away.
  std::size_t violations = 0;
  double max_steps = 0.0;
  std::size_t worst = 0;
  float worst_got = 0.0f;
  float worst_want = 0.0f;

  std::string to_string() const;
};

// Each element must be within `max_steps` bf16 steps of `want`, a step measured in the binade of
// `want` itself. Unlike a relative bound this does not penalize a value that rounds across a power
// of two, where one step of the larger binade is two of the smaller.
StepStats compare_bf16_steps(std::span<const float> got, std::span<const float> want,
                             double max_steps);

} // namespace cookillm::testing
