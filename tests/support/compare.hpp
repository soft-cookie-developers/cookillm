#pragma once

// Comparing computed values against a reference within a tolerance, with enough numbers in the
// result to see how far off a failure is.

#include <cstddef>
#include <span>
#include <string>

namespace cookillm::testing {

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

// Each element must satisfy |got - want| <= relative * |want| + absolute_of_rms * rms(want).
// The rms term gives elements near zero, where a relative bound means nothing, the same slack as
// a typical element.
CloseStats compare_close(std::span<const float> got, std::span<const float> want, double relative,
                         double absolute_of_rms);

} // namespace cookillm::testing
