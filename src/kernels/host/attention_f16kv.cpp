#include "kernels/host/attention_f16kv.hpp"

#include "core/half.hpp"
#include "kernels/host/attention_rows.hpp"

#include <cstdint>
#include <string>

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
  const std::int64_t kv_heads = k_cache.shape()[2];
  const std::int64_t dim = k_cache.shape()[3];
  const auto* keys = static_cast<const std::uint16_t*>(k_cache.data());
  const auto* values = static_cast<const std::uint16_t*>(v_cache.data());
  return attention_rows(
      out, q, k_cache.shape()[0], k_cache.shape()[1], kv_heads, slots, positions, scale, selected,
      counts,
      [&](std::int64_t at, std::int64_t kvh, std::int64_t i) {
        return f16_bits_to_float(keys[(at * kv_heads + kvh) * dim + i]);
      },
      [&](std::int64_t at, std::int64_t kvh, std::int64_t i) {
        return f16_bits_to_float(values[(at * kv_heads + kvh) * dim + i]);
      });
}

} // namespace cookillm::host
