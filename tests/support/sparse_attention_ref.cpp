#include "support/sparse_attention_ref.hpp"

#include "core/half.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace cookillm::testing {
namespace {

constexpr double kU32 = 1.0 / 16777216.0; // 2^-24
constexpr double kU16 = 1.0 / 2048.0;     // 2^-11
constexpr double kEta = 1.0 / 33554432.0; // 2^-25, half the smallest float16 subnormal
constexpr double kLn2 = 0.69314718055994531;
constexpr double kLog2E = 1.4426950408889634;

} // namespace

SparseAttentionRow sparse_attention_row(const SparseAttentionInputs& in, std::int64_t t,
                                        std::int64_t h, std::span<const std::int32_t> cells,
                                        std::int64_t listed, std::int64_t chunks) {
  const auto dim = static_cast<std::size_t>(in.dim);
  const std::int64_t group = in.heads / in.kv_heads;
  const std::int64_t kv = h / group;
  const float* q = in.q.data() + static_cast<std::size_t>((t * in.heads + h) * in.dim);
  std::vector<double> q16(dim);
  for (std::size_t d = 0; d < dim; ++d) {
    q16[d] = f16_bits_to_float(float_to_f16_bits(q[d]));
  }
  const auto row = [&](std::span<const std::uint16_t> cache, std::int32_t cell) {
    return cache.data() + static_cast<std::size_t>((cell * in.kv_heads + kv) * in.dim);
  };

  // Scores and the bound on each one's error, in natural-log units.
  const std::size_t count = cells.size();
  std::vector<double> score(count);
  std::vector<double> score_error(count);
  for (std::size_t c = 0; c < count; ++c) {
    const std::uint16_t* k = row(in.k, cells[c]);
    double dot = 0.0;
    double abs_dot = 0.0;
    double abs_dot16 = 0.0;
    for (std::size_t d = 0; d < dim; ++d) {
      const double kd = f16_bits_to_float(k[d]);
      dot += q[d] * kd;
      abs_dot += std::fabs(q[d] * kd);
      abs_dot16 += std::fabs(q16[d] * kd);
    }
    score[c] = in.scale * dot;
    // q's rounding, then float32 sums of dim products (2u each: the tensor cores may truncate).
    score_error[c] =
        in.scale * (kU16 * abs_dot + static_cast<double>(dim) * 2.0 * kU32 * abs_dot16);
  }
  const double top = *std::max_element(score.begin(), score.end());
  const double top2 = std::fabs(top) * kLog2E;

  std::vector<double> p(count);
  std::vector<double> rho(count);
  for (std::size_t c = 0; c < count; ++c) {
    p[c] = std::exp(score[c] - top);
    const double x = std::fabs(score[c]) * kLog2E;
    rho[c] = score_error[c] +
             // the product by scale * log2(e) and its own rounding, the subtraction of the
             // maximum, and the changes of maximum the earlier rescalings subtracted
             kLn2 * 2.0 * kU32 * (x + std::fabs(x - top2) + 2.0 * std::max(x, top2)) +
             // exp2f's 2 ulp, once for the weight and once per rescaling, and the float16 weight
             2.0 * 2.0 * kU32 * static_cast<double>(chunks + 1) + kU16;
  }

  SparseAttentionRow result;
  result.want.assign(dim, 0.0);
  result.bound.assign(dim, 0.0);
  double total = 0.0;
  double low_total = 0.0;
  for (std::size_t c = 0; c < count; ++c) {
    total += p[c];
    low_total += std::max(p[c] * std::exp(-rho[c]) - kEta, 0.0);
  }
  for (std::size_t c = 0; c < count; ++c) {
    const std::uint16_t* v = row(in.v, cells[c]);
    for (std::size_t d = 0; d < dim; ++d) {
      result.want[d] += p[c] * f16_bits_to_float(v[d]);
    }
  }
  for (std::size_t d = 0; d < dim; ++d) {
    result.want[d] /= total;
  }
  const double gamma = static_cast<double>(listed + 2 * chunks + 8) * 2.0 * kU32;
  std::vector<double> weight_error(dim, 0.0);
  std::vector<double> magnitude(dim, 0.0);
  for (std::size_t c = 0; c < count; ++c) {
    const std::uint16_t* v = row(in.v, cells[c]);
    const double off = p[c] * std::expm1(rho[c]) + kEta;
    const double high = p[c] * std::exp(rho[c]) + kEta;
    for (std::size_t d = 0; d < dim; ++d) {
      const double vd = f16_bits_to_float(v[d]);
      weight_error[d] += off * std::fabs(vd - result.want[d]);
      magnitude[d] += high * std::fabs(vd);
    }
  }
  for (std::size_t d = 0; d < dim; ++d) {
    result.bound[d] = weight_error[d] / low_total +
                      gamma * (magnitude[d] / low_total + std::fabs(result.want[d]));
  }
  return result;
}

} // namespace cookillm::testing
