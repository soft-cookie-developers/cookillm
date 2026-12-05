#include "support/compare.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>

namespace cookillm::testing {

std::string CloseStats::to_string() const {
  std::ostringstream out;
  out << violations << " of " << count << " outside tolerance (first at " << first_violation
      << "), max abs error " << max_abs_error << ", reference rms " << reference_rms
      << ", absolute slack " << absolute;
  return out.str();
}

CloseStats compare_close(std::span<const float> got, std::span<const float> want, double relative,
                         double absolute_of_rms) {
  CloseStats stats;
  stats.count = want.size();
  if (got.size() != want.size()) {
    stats.violations = std::max(got.size(), want.size());
    return stats;
  }
  double sum_squares = 0.0;
  for (const float w : want) {
    sum_squares += static_cast<double>(w) * w;
  }
  stats.reference_rms =
      want.empty() ? 0.0 : std::sqrt(sum_squares / static_cast<double>(want.size()));
  stats.absolute = absolute_of_rms * stats.reference_rms;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double error = std::abs(static_cast<double>(got[i]) - want[i]);
    stats.max_abs_error = std::max(stats.max_abs_error, error);
    // A NaN error compares false, so it counts as a violation.
    if (!(error <= relative * std::abs(static_cast<double>(want[i])) + stats.absolute)) {
      if (stats.violations == 0) {
        stats.first_violation = i;
      }
      ++stats.violations;
    }
  }
  return stats;
}

} // namespace cookillm::testing
