#include "kernels/host/hyper_connection.hpp"

#include <cmath>
#include <cstdint>

namespace cookillm::host {
namespace {

float sigmoid(float z) {
  return 1.0f / (1.0f + std::exp(-z));
}

} // namespace

void hc_expand(const TensorView& res, const TensorView& x) {
  const std::int64_t n = res.shape()[0];
  const std::int64_t hc = res.shape()[1];
  const std::int64_t dim = res.shape()[2];
  const auto* src = static_cast<const float*>(x.data());
  auto* dst = static_cast<float*>(res.data());
  for (std::int64_t t = 0; t < n; ++t) {
    for (std::int64_t s = 0; s < hc; ++s) {
      for (std::int64_t i = 0; i < dim; ++i) {
        dst[(t * hc + s) * dim + i] = src[t * dim + i];
      }
    }
  }
}

void hc_pair(const TensorView& out, const TensorView& shared, const TensorView& streams) {
  const std::int64_t n = streams.shape()[0];
  const std::int64_t hc = streams.shape()[1];
  const std::int64_t dim = streams.shape()[2];
  const auto* e = static_cast<const float*>(shared.data());
  const auto* h = static_cast<const float*>(streams.data());
  auto* dst = static_cast<float*>(out.data());
  for (std::int64_t t = 0; t < n; ++t) {
    for (std::int64_t s = 0; s < hc; ++s) {
      float* row = dst + (t * hc + s) * 2 * dim;
      for (std::int64_t i = 0; i < dim; ++i) {
        row[i] = e[t * dim + i];
        row[dim + i] = h[(t * hc + s) * dim + i];
      }
    }
  }
}

void hc_low_rank(const TensorView& lo, const TensorView& inject, const TensorView& proj, int hc) {
  const std::int64_t n = proj.shape()[0];
  const std::int64_t width = proj.shape()[1];
  const std::int64_t low_rank = lo.shape()[1];
  const float scale = 1.0f / static_cast<float>(hc);
  const auto* p = static_cast<const float*>(proj.data());
  auto* l = static_cast<float*>(lo.data());
  for (std::int64_t t = 0; t < n; ++t) {
    for (std::int64_t i = 0; i < low_rank; ++i) {
      const float z = p[t * width + i] * scale;
      l[t * low_rank + i] = z / (1.0f + std::exp(-z));
    }
    if (inject.rank() != 0) {
      auto* j = static_cast<float*>(inject.data());
      for (std::int64_t s = 0; s < hc; ++s) {
        j[t * hc + s] = p[t * width + low_rank + s] * scale;
      }
    }
  }
}

void hc_mix(const TensorView& out, const TensorView& xn, const TensorView& gate) {
  const std::int64_t n = xn.shape()[0];
  const std::int64_t hc = xn.shape()[1];
  const std::int64_t dim = xn.shape()[2];
  const auto* x = static_cast<const float*>(xn.data());
  const auto* g = static_cast<const float*>(gate.data());
  auto* y = static_cast<float*>(out.data());
  for (std::int64_t t = 0; t < n; ++t) {
    for (std::int64_t i = 0; i < dim; ++i) {
      float sum = 0.0f;
      for (std::int64_t s = 0; s < hc; ++s) {
        const std::int64_t at = (t * hc + s) * dim + i;
        sum += x[at] * sigmoid(g[at]);
      }
      y[t * dim + i] = sum * (1.0f / static_cast<float>(hc));
    }
  }
}

void hc_combine(const TensorView& res, const TensorView& block, const TensorView& inject) {
  const std::int64_t n = res.shape()[0];
  const std::int64_t hc = res.shape()[1];
  const std::int64_t dim = res.shape()[2];
  auto* r = static_cast<float*>(res.data());
  const auto* b = static_cast<const float*>(block.data());
  const auto* j = static_cast<const float*>(inject.data());
  for (std::int64_t t = 0; t < n; ++t) {
    for (std::int64_t s = 0; s < hc; ++s) {
      const float w = 2.0f * sigmoid(j[t * hc + s]);
      for (std::int64_t i = 0; i < dim; ++i) {
        r[(t * hc + s) * dim + i] += b[t * dim + i] * w;
      }
    }
  }
}

} // namespace cookillm::host
