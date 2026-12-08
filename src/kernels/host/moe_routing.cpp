#include "kernels/host/moe_routing.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace cookillm::host {

void moe_route(const TensorView& ids, const TensorView& weights, const TensorView& logits) {
  const std::int64_t n = logits.shape()[0];
  const std::int64_t experts = logits.shape()[1];
  const std::int64_t k = ids.shape()[1];
  const auto* x = static_cast<const float*>(logits.data());
  auto* chosen = static_cast<std::int32_t*>(ids.data());
  auto* w = static_cast<float*>(weights.data());
  std::vector<float> p(static_cast<std::size_t>(experts));
  std::vector<std::int32_t> order(static_cast<std::size_t>(experts));
  for (std::int64_t t = 0; t < n; ++t) {
    const float* row = x + t * experts;
    const float max = *std::max_element(row, row + experts);
    float sum = 0.0f;
    for (std::int64_t e = 0; e < experts; ++e) {
      p[static_cast<std::size_t>(e)] = std::exp(row[e] - max);
      sum += p[static_cast<std::size_t>(e)];
    }
    for (float& v : p) {
      v /= sum;
    }
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](std::int32_t a, std::int32_t b) {
      return p[static_cast<std::size_t>(a)] > p[static_cast<std::size_t>(b)];
    });
    float chosen_sum = 0.0f;
    for (std::int64_t j = 0; j < k; ++j) {
      chosen_sum += p[static_cast<std::size_t>(order[static_cast<std::size_t>(j)])];
    }
    const float divisor = std::max(chosen_sum, 6.103515625e-5f);
    for (std::int64_t j = 0; j < k; ++j) {
      const std::int32_t e = order[static_cast<std::size_t>(j)];
      chosen[t * k + j] = e;
      w[t * k + j] = p[static_cast<std::size_t>(e)] / divisor;
    }
  }
}

void moe_combine(const TensorView& out, const TensorView& experts, const TensorView& weights,
                 const TensorView& shared, const TensorView& shared_logit) {
  const std::int64_t n = experts.shape()[0];
  const std::int64_t k = experts.shape()[1];
  const std::int64_t dim = experts.shape()[2];
  const auto* y = static_cast<const float*>(experts.data());
  const auto* w = static_cast<const float*>(weights.data());
  const auto* s = static_cast<const float*>(shared.data());
  const auto* g = static_cast<const float*>(shared_logit.data());
  auto* o = static_cast<float*>(out.data());
  for (std::int64_t t = 0; t < n; ++t) {
    const float gate = 1.0f / (1.0f + std::exp(-g[t]));
    for (std::int64_t i = 0; i < dim; ++i) {
      float sum = 0.0f;
      for (std::int64_t j = 0; j < k; ++j) {
        sum += y[(t * k + j) * dim + i] * w[t * k + j];
      }
      o[t * dim + i] = sum + s[t * dim + i] * gate;
    }
  }
}

} // namespace cookillm::host
