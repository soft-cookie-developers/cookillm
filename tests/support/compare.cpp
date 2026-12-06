#include "support/compare.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>

namespace cookillm::testing {
namespace {

std::string got_text(float value) {
  std::ostringstream out;
  out.precision(9);
  out << value;
  return out.str();
}

} // namespace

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

namespace {

double rms(std::span<const float> values) {
  double sum_squares = 0.0;
  for (const float v : values) {
    sum_squares += static_cast<double>(v) * v;
  }
  return values.empty() ? 0.0 : std::sqrt(sum_squares / static_cast<double>(values.size()));
}

// Counts elements whose error exceeds allowed(i).
template <typename Allowed>
CloseStats count_outside(std::span<const float> got, std::span<const float> want, Allowed allowed) {
  CloseStats stats;
  stats.count = want.size();
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double error = std::abs(static_cast<double>(got[i]) - want[i]);
    stats.max_abs_error = std::max(stats.max_abs_error, error);
    // A NaN error compares false, so it counts as a violation.
    if (!(error <= allowed(i))) {
      if (stats.violations == 0) {
        stats.first_violation = i;
      }
      ++stats.violations;
    }
  }
  return stats;
}

} // namespace

CloseStats compare_bf16_sum(std::span<const float> got, std::span<const float> want,
                            double absolute_of_rms) {
  if (got.size() != want.size()) {
    CloseStats stats;
    stats.count = want.size();
    stats.violations = std::max(got.size(), want.size());
    return stats;
  }
  const double absolute = absolute_of_rms * rms(want);
  CloseStats stats =
      count_outside(got, want, [&](std::size_t i) { return bf16_step(want[i]) + absolute; });
  stats.reference_rms = rms(want);
  stats.absolute = absolute;
  return stats;
}

CloseStats compare_within(std::span<const float> got, std::span<const float> want,
                          std::span<const double> bounds) {
  if (got.size() != want.size() || bounds.size() != want.size()) {
    CloseStats stats;
    stats.count = want.size();
    stats.violations = std::max({got.size(), want.size(), bounds.size()});
    return stats;
  }
  CloseStats stats = count_outside(got, want, [&](std::size_t i) { return bounds[i]; });
  stats.reference_rms = rms(want);
  return stats;
}

CloseStats compare_residual_sum(std::span<const float> got, std::span<const float> want,
                                std::span<const float> y_want, double absolute_of_rms) {
  if (got.size() != want.size() || y_want.size() != want.size()) {
    CloseStats stats;
    stats.count = want.size();
    stats.violations = std::max({got.size(), want.size(), y_want.size()});
    return stats;
  }
  const double absolute = absolute_of_rms * rms(y_want);
  CloseStats stats = count_outside(got, want, [&](std::size_t i) {
    return bf16_step(want[i]) + bf16_step(y_want[i]) + absolute;
  });
  stats.reference_rms = rms(y_want);
  stats.absolute = absolute;
  return stats;
}

std::string StepStats::to_string() const {
  std::ostringstream out;
  out << violations << " of " << count << " too many bf16 steps away; worst " << max_steps
      << " steps at " << worst << " (got " << got_text(worst_got) << ", want "
      << got_text(worst_want) << ")";
  return out.str();
}

double bf16_step(float value) {
  const float magnitude = std::abs(value);
  constexpr float kSmallestNormal = 1.17549435e-38f;
  int exponent = 0;
  // frexp gives magnitude = m * 2^exponent with m in [0.5, 1), so the binade is 2^(exponent - 1).
  std::frexp(std::max(magnitude, kSmallestNormal), &exponent);
  return std::ldexp(1.0, exponent - 1 - 7);
}

StepStats compare_bf16_steps(std::span<const float> got, std::span<const float> want,
                             double max_steps) {
  StepStats stats;
  stats.count = want.size();
  if (got.size() != want.size()) {
    stats.violations = std::max(got.size(), want.size());
    return stats;
  }
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double steps =
        std::abs(static_cast<double>(got[i]) - static_cast<double>(want[i])) / bf16_step(want[i]);
    // A NaN compares false, so it counts as a violation.
    if (!(steps <= max_steps)) {
      ++stats.violations;
    }
    if (!(steps <= stats.max_steps)) {
      stats.max_steps = steps;
      stats.worst = i;
      stats.worst_got = got[i];
      stats.worst_want = want[i];
    }
  }
  return stats;
}

} // namespace cookillm::testing
