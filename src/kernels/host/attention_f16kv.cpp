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
  const std::int64_t heads = k.shape()[1];
  const std::int64_t dim = k.shape()[2];
  const std::int64_t row = heads * dim;
  const std::int64_t capacity = k_cache.shape()[1];
  const auto* slot_ids = static_cast<const std::int32_t*>(slots.data());
  const auto* pos = static_cast<const std::int32_t*>(positions.data());
  for (std::int64_t t = 0; t < n; ++t) {
    COOKILLM_RETURN_IF_ERROR(check_row(slot_ids[t], pos[t], k_cache));
    const std::int64_t at = (slot_ids[t] * capacity + pos[t]) * row;
    for (std::int64_t h = 0; h < heads; ++h) {
      const float* kh =
          static_cast<const float*>(k.data()) + t * k.strides()[0] + h * k.strides()[1];
      const float* vh =
          static_cast<const float*>(v.data()) + t * v.strides()[0] + h * v.strides()[1];
      for (std::int64_t i = 0; i < dim; ++i) {
        static_cast<std::uint16_t*>(k_cache.data())[at + h * dim + i] = float_to_f16_bits(kh[i]);
        static_cast<std::uint16_t*>(v_cache.data())[at + h * dim + i] = float_to_f16_bits(vh[i]);
      }
    }
  }
  return Status::ok();
}

Status attention_decode_f16kv(const TensorView& out, const TensorView& q, const TensorView& k_cache,
                              const TensorView& v_cache, const TensorView& slots,
                              const TensorView& positions, float scale, const TensorView& selected,
                              const TensorView& counts) {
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
    // The positions read: 0 to pos, or the row's selected positions.
    std::vector<std::int64_t> read;
    if (selected.rank() != 0) {
      const std::int64_t width = selected.shape()[1];
      const auto* picks = static_cast<const std::int32_t*>(selected.data()) + t * width;
      const std::int32_t count = static_cast<const std::int32_t*>(counts.data())[t];
      if (count < 0 || count > width) {
        return Status(StatusCode::kInvalidArgument,
                      "row " + std::to_string(t) + " selects " + std::to_string(count) +
                          " positions, outside 0 to " + std::to_string(width));
      }
      read.assign(picks, picks + count);
      for (const std::int64_t p : read) {
        if (p < 0 || p > pos[t]) {
          return Status(StatusCode::kInvalidArgument,
                        "row " + std::to_string(t) + " selects position " + std::to_string(p) +
                            ", past its own " + std::to_string(pos[t]));
        }
      }
    } else {
      for (std::int64_t p = 0; p <= pos[t]; ++p) {
        read.push_back(p);
      }
    }
    const auto length = static_cast<std::int64_t>(read.size());
    std::vector<float> scores(static_cast<std::size_t>(length));
    for (std::int64_t h = 0; h < heads; ++h) {
      const float* qh = query + (t * heads + h) * dim;
      const std::int64_t kvh = h / group;
      for (std::int64_t k = 0; k < length; ++k) {
        const std::int64_t p = read[static_cast<std::size_t>(k)];
        const std::uint16_t* kp = keys + ((slot_ids[t] * capacity + p) * kv_heads + kvh) * dim;
        float dot = 0.0f;
        for (std::int64_t i = 0; i < dim; ++i) {
          dot += qh[i] * f16_bits_to_float(kp[i]);
        }
        scores[static_cast<std::size_t>(k)] = dot * scale;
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
        for (std::int64_t k = 0; k < length; ++k) {
          const std::int64_t p = read[static_cast<std::size_t>(k)];
          const std::uint16_t* vp = values + ((slot_ids[t] * capacity + p) * kv_heads + kvh) * dim;
          acc += scores[static_cast<std::size_t>(k)] * f16_bits_to_float(vp[i]);
        }
        yh[i] = acc / sum;
      }
    }
  }
  return Status::ok();
}

} // namespace cookillm::host
