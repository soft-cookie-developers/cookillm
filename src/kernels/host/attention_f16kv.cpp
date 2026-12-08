#include "kernels/host/attention_f16kv.hpp"

#include "core/half.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace cookillm::host {
namespace {

Status check_row(std::int32_t slot, std::int32_t position, const TensorView& cache) {
  if (slot < 0 || slot >= cache.shape()[0] || position < 0 || position >= cache.shape()[1]) {
    return Status(StatusCode::kInvalidArgument,
                  "slot " + std::to_string(slot) + ", position " + std::to_string(position) +
                      " is outside the cache " + cache.shape().to_string());
  }
  return Status::ok();
}

} // namespace

Status write_kv_f16(const TensorView& k_cache, const TensorView& v_cache, const TensorView& k,
                    const TensorView& v, const TensorView& slots, const TensorView& positions) {
  const std::int64_t n = k.shape()[0];
  const std::int64_t row = k.shape()[1] * k.shape()[2];
  const std::int64_t capacity = k_cache.shape()[1];
  const auto* slot_ids = static_cast<const std::int32_t*>(slots.data());
  const auto* pos = static_cast<const std::int32_t*>(positions.data());
  for (std::int64_t t = 0; t < n; ++t) {
    COOKILLM_RETURN_IF_ERROR(check_row(slot_ids[t], pos[t], k_cache));
    const std::int64_t at = (slot_ids[t] * capacity + pos[t]) * row;
    for (std::int64_t i = 0; i < row; ++i) {
      static_cast<std::uint16_t*>(k_cache.data())[at + i] =
          float_to_f16_bits(static_cast<const float*>(k.data())[t * row + i]);
      static_cast<std::uint16_t*>(v_cache.data())[at + i] =
          float_to_f16_bits(static_cast<const float*>(v.data())[t * row + i]);
    }
  }
  return Status::ok();
}

Status attention_decode_f16kv(const TensorView& out, const TensorView& q, const TensorView& k_cache,
                              const TensorView& v_cache, const TensorView& slots,
                              const TensorView& positions, float scale) {
  const std::int64_t n = q.shape()[0];
  const std::int64_t heads = q.shape()[1];
  const std::int64_t dim = q.shape()[2];
  const std::int64_t capacity = k_cache.shape()[1];
  const std::int64_t kv_heads = k_cache.shape()[2];
  const std::int64_t group = heads / kv_heads;
  const auto* slot_ids = static_cast<const std::int32_t*>(slots.data());
  const auto* pos = static_cast<const std::int32_t*>(positions.data());
  const auto* keys = static_cast<const std::uint16_t*>(k_cache.data());
  const auto* values = static_cast<const std::uint16_t*>(v_cache.data());
  const auto* query = static_cast<const float*>(q.data());
  auto* y = static_cast<float*>(out.data());
  for (std::int64_t t = 0; t < n; ++t) {
    COOKILLM_RETURN_IF_ERROR(check_row(slot_ids[t], pos[t], k_cache));
    const std::int64_t length = pos[t] + 1;
    std::vector<float> scores(static_cast<std::size_t>(length));
    for (std::int64_t h = 0; h < heads; ++h) {
      const float* qh = query + (t * heads + h) * dim;
      const std::int64_t kvh = h / group;
      for (std::int64_t p = 0; p < length; ++p) {
        const std::uint16_t* kp = keys + ((slot_ids[t] * capacity + p) * kv_heads + kvh) * dim;
        float dot = 0.0f;
        for (std::int64_t i = 0; i < dim; ++i) {
          dot += qh[i] * f16_bits_to_float(kp[i]);
        }
        scores[static_cast<std::size_t>(p)] = dot * scale;
      }
      const float max = *std::max_element(scores.begin(), scores.end());
      float sum = 0.0f;
      for (float& s : scores) {
        s = std::exp(s - max);
        sum += s;
      }
      float* yh = y + (t * heads + h) * dim;
      for (std::int64_t i = 0; i < dim; ++i) {
        float acc = 0.0f;
        for (std::int64_t p = 0; p < length; ++p) {
          const std::uint16_t* vp = values + ((slot_ids[t] * capacity + p) * kv_heads + kvh) * dim;
          acc += scores[static_cast<std::size_t>(p)] * f16_bits_to_float(vp[i]);
        }
        yh[i] = acc / sum;
      }
    }
  }
  return Status::ok();
}

} // namespace cookillm::host
