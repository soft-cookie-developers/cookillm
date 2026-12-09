#include "kernels/host/qsa_indexer.hpp"

#include "core/half.hpp"
#include "kernels/host/f32_norm.hpp"
#include "kernels/host/f32_rope.hpp"
#include "kernels/host/q4_0_block.hpp"
#include "kernels/qsa_indexer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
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

// The bytes of a cache row's key: part 0 the raw key, part 1 the pooled key.
std::uint8_t* cache_key(const TensorView& cache, std::int64_t slot, std::int64_t position,
                        int part) {
  const std::int64_t bytes =
      cache.shape()[3] * static_cast<std::int64_t>(dtype_size(cache.dtype()));
  return static_cast<std::uint8_t*>(cache.data()) +
         ((slot * cache.shape()[1] + position) * 2 + part) * bytes;
}

// A key of the cache as floats.
std::vector<float> read_key(const TensorView& cache, std::int64_t slot, std::int64_t position,
                            int part) {
  const std::uint8_t* key = cache_key(cache, slot, position, part);
  const std::int64_t dim = qsa_key_size(cache);
  std::vector<float> values(static_cast<std::size_t>(dim));
  for (std::int64_t i = 0; i < dim; ++i) {
    if (cache.dtype() == DType::kU8) {
      values[static_cast<std::size_t>(i)] = q4_0_value(key + i / kQ4_0BlockValues * kQ4_0BlockBytes,
                                                       static_cast<int>(i % kQ4_0BlockValues));
    } else {
      std::uint16_t bits = 0;
      std::memcpy(&bits, key + 2 * i, 2);
      values[static_cast<std::size_t>(i)] = f16_bits_to_float(bits);
    }
  }
  return values;
}

// Stores `values` as a key of the cache, rounded to its format.
void write_key(const TensorView& cache, std::int64_t slot, std::int64_t position, int part,
               const float* values) {
  std::uint8_t* key = cache_key(cache, slot, position, part);
  const std::int64_t dim = qsa_key_size(cache);
  if (cache.dtype() == DType::kU8) {
    for (std::int64_t b = 0; b < dim / kQ4_0BlockValues; ++b) {
      quantize_q4_0_block(values + b * kQ4_0BlockValues, key + b * kQ4_0BlockBytes);
    }
    return;
  }
  for (std::int64_t i = 0; i < dim; ++i) {
    const std::uint16_t bits = float_to_f16_bits(values[i]);
    std::memcpy(key + 2 * i, &bits, 2);
  }
}

// The score of one block as lightning_indexer_kernel_vec computes it: lane l of a warp multiplies
// and adds values 4l to 4l + 3 in order, the lanes' sums meet in an xor butterfly, and each head's
// rectified sum is added times the weight, head by head.
float block_score(const float* q, std::int64_t heads, const std::vector<float>& pooled,
                  float weight) {
  constexpr int kLanes = 32;
  float score = 0.0f;
  for (std::int64_t h = 0; h < heads; ++h) {
    const float* qh = q + h * kLanes * 4;
    std::array<float, kLanes> lanes{};
    for (int l = 0; l < kLanes; ++l) {
      float acc = 0.0f;
      for (int i = 4 * l; i < 4 * l + 4; ++i) {
        acc = std::fma(qh[i], pooled[static_cast<std::size_t>(i)], acc);
      }
      lanes[static_cast<std::size_t>(l)] = acc;
    }
    for (int offset = kLanes / 2; offset > 0; offset /= 2) {
      std::array<float, kLanes> next{};
      for (int l = 0; l < kLanes; ++l) {
        next[static_cast<std::size_t>(l)] =
            lanes[static_cast<std::size_t>(l)] + lanes[static_cast<std::size_t>(l ^ offset)];
      }
      lanes = next;
    }
    const float sum = lanes[0] > 0.0f ? lanes[0] : 0.0f;
    score = std::fma(sum, weight, score);
  }
  return score;
}

} // namespace

Status qsa_write_keys(const TensorView& cache, const TensorView& keys, const TensorView& slots,
                      const TensorView& positions, const TensorView& norm, float eps, int ratio,
                      std::int64_t rotary_dim, float base) {
  const std::int64_t n = keys.shape()[0];
  const std::int64_t dim = qsa_key_size(cache);
  const auto* slot_ids = static_cast<const std::int32_t*>(slots.data());
  const auto* pos = static_cast<const std::int32_t*>(positions.data());
  const auto* k = static_cast<const float*>(keys.data());
  for (std::int64_t t = 0; t < n; ++t) {
    COOKILLM_RETURN_IF_ERROR(check_row(slot_ids[t], pos[t], cache));
    write_key(cache, slot_ids[t], pos[t], 0, k + t * keys.strides()[0]);
    if ((pos[t] + 1) % ratio != 0) {
      continue;
    }
    const std::int32_t first = pos[t] - ratio + 1;
    std::vector<float> pooled = read_key(cache, slot_ids[t], first, 0);
    for (int m = 1; m < ratio; ++m) {
      const std::vector<float> member = read_key(cache, slot_ids[t], first + m, 0);
      for (std::size_t i = 0; i < pooled.size(); ++i) {
        pooled[i] = pooled[i] + member[i];
      }
    }
    for (float& x : pooled) {
      x = x * (1.0f / static_cast<float>(ratio));
    }
    const TensorView view =
        TensorView::contiguous(pooled.data(), DType::kF32, Dims({1, 1, dim}), Device::kHost)
            .value();
    rms_norm_f32(view, view, norm, eps);
    std::int32_t first_position = first;
    const TensorView first_view =
        TensorView::contiguous(&first_position, DType::kI32, Dims({1}), Device::kHost).value();
    rope_neox_f32(view, first_view, rotary_dim, base);
    write_key(cache, slot_ids[t], pos[t], 1, pooled.data());
  }
  return Status::ok();
}

Status qsa_select(const TensorView& selected, const TensorView& counts, const TensorView& q,
                  const TensorView& cache, const TensorView& slots, const TensorView& positions,
                  int ratio, std::int64_t top_k, float weight) {
  const std::int64_t n = q.shape()[0];
  const std::int64_t heads = q.shape()[1];
  const std::int64_t dim = q.shape()[2];
  const std::int64_t width = selected.shape()[1];
  const std::int64_t budget = top_k / ratio;
  const auto* slot_ids = static_cast<const std::int32_t*>(slots.data());
  const auto* pos = static_cast<const std::int32_t*>(positions.data());
  auto* out = static_cast<std::int32_t*>(selected.data());
  auto* count = static_cast<std::int32_t*>(counts.data());
  for (std::int64_t t = 0; t < n; ++t) {
    COOKILLM_RETURN_IF_ERROR(check_row(slot_ids[t], pos[t], cache));
    std::int32_t* row = out + t * width;
    const std::int64_t blocks = (pos[t] + 1) / ratio;
    if (blocks <= budget) {
      for (std::int32_t p = 0; p <= pos[t]; ++p) {
        row[p] = p;
      }
      count[t] = pos[t] + 1;
      continue;
    }
    std::vector<float> scores(static_cast<std::size_t>(blocks));
    for (std::int64_t b = 0; b < blocks; ++b) {
      scores[static_cast<std::size_t>(b)] =
          block_score(static_cast<const float*>(q.data()) + t * heads * dim, heads,
                      read_key(cache, slot_ids[t], b * ratio + ratio - 1, 1), weight);
    }
    // The budget-th largest score, and how many blocks at that score are taken, lowest first.
    std::vector<float> sorted = scores;
    std::nth_element(sorted.begin(), sorted.begin() + (budget - 1), sorted.end(),
                     std::greater<float>());
    const float cut = sorted[static_cast<std::size_t>(budget - 1)];
    std::int64_t ties = budget;
    for (const float s : scores) {
      ties -= s > cut ? 1 : 0;
    }
    std::int64_t written = 0;
    for (std::int64_t b = 0; b < blocks; ++b) {
      const float s = scores[static_cast<std::size_t>(b)];
      const bool take = s > cut || (s == cut && ties-- > 0);
      if (take) {
        for (int m = 0; m < ratio; ++m) {
          row[written++] = static_cast<std::int32_t>(b * ratio + m);
        }
      }
    }
    for (std::int64_t p = blocks * ratio; p <= pos[t]; ++p) {
      row[written++] = static_cast<std::int32_t>(p);
    }
    count[t] = static_cast<std::int32_t>(written);
  }
  return Status::ok();
}

} // namespace cookillm::host
