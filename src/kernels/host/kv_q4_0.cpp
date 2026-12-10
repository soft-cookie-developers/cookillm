#include "kernels/host/kv_q4_0.hpp"

#include "kernels/host/attention_rows.hpp"
#include "kernels/host/hadamard.hpp"
#include "kernels/host/q4_0_block.hpp"
#include "kernels/kv_q4_0.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace cookillm::host {
namespace {

// Turns one head in blocks of `block` values and writes it as q4_0 blocks at `to`.
void write_head(const float* head, std::int64_t dim, std::int64_t block, std::uint8_t* to) {
  std::vector<float> turned(head, head + dim);
  hadamard_blocks(turned.data(), dim, block);
  for (std::int64_t b = 0; b < dim / kQ4_0BlockValues; ++b) {
    quantize_q4_0_block(turned.data() + b * kQ4_0BlockValues, to + b * kQ4_0BlockBytes);
  }
}

} // namespace

Status write_kv_q4_0(const TensorView& k_cache, const TensorView& v_cache, const TensorView& k,
                     const TensorView& v, const TensorView& slots, const TensorView& positions) {
  const std::int64_t n = k.shape()[0];
  const std::int64_t heads = k.shape()[1];
  const std::int64_t dim = k.shape()[2];
  const std::int64_t head_bytes = k_cache.shape()[3];
  const std::int64_t capacity = k_cache.shape()[1];
  const auto* slot_ids = static_cast<const std::int32_t*>(slots.data());
  const auto* pos = static_cast<const std::int32_t*>(positions.data());
  for (std::int64_t t = 0; t < n; ++t) {
    if (slot_ids[t] < 0 || slot_ids[t] >= k_cache.shape()[0] || pos[t] < 0 || pos[t] >= capacity) {
      return Status(StatusCode::kInvalidArgument,
                    "slot " + std::to_string(slot_ids[t]) + ", position " + std::to_string(pos[t]) +
                        " is outside the cache " + k_cache.shape().to_string());
    }
    const std::int64_t at = (slot_ids[t] * capacity + pos[t]) * heads * head_bytes;
    for (std::int64_t h = 0; h < heads; ++h) {
      write_head(static_cast<const float*>(k.data()) + t * k.strides()[0] + h * k.strides()[1], dim,
                 key_rotation_block(dim),
                 static_cast<std::uint8_t*>(k_cache.data()) + at + h * head_bytes);
      write_head(static_cast<const float*>(v.data()) + t * v.strides()[0] + h * v.strides()[1], dim,
                 kValueRotationBlock,
                 static_cast<std::uint8_t*>(v_cache.data()) + at + h * head_bytes);
    }
  }
  return Status::ok();
}

void rotate_heads_f32(const TensorView& x, std::int64_t block) {
  hadamard_blocks(static_cast<float*>(x.data()), x.numel(), block);
}

Status attention_decode_q4kv(const TensorView& out, const TensorView& q, const TensorView& k_cache,
                             const TensorView& v_cache, const TensorView& slots,
                             const TensorView& positions, float scale, const TensorView& selected,
                             const TensorView& counts) {
  const std::int64_t kv_heads = k_cache.shape()[2];
  const std::int64_t head_bytes = k_cache.shape()[3];
  const auto read = [&](const TensorView& cache) {
    const auto* bytes = static_cast<const std::uint8_t*>(cache.data());
    return [=](std::int64_t at, std::int64_t kvh, std::int64_t i) {
      const std::uint8_t* head = bytes + (at * kv_heads + kvh) * head_bytes;
      return q4_0_value(head + i / kQ4_0BlockValues * kQ4_0BlockBytes,
                        static_cast<int>(i % kQ4_0BlockValues));
    };
  };
  return attention_rows(out, q, k_cache.shape()[0], k_cache.shape()[1], kv_heads, slots, positions,
                        scale, selected, counts, read(k_cache), read(v_cache));
}

} // namespace cookillm::host
