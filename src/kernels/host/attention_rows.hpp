#pragma once

// Decode attention on the host over a key/value cache of any layout: the reference of the CUDA
// kernels, a softmax in float32 over each row's positions. KeyAt and ValueAt read value i of kv
// head kvh at row (slot * capacity + position) of the cache, as a float.

#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace cookillm::host {

template <typename KeyAt, typename ValueAt>
Status attention_rows(const TensorView& out, const TensorView& q, std::int64_t slot_count,
                      std::int64_t capacity, std::int64_t kv_heads, const TensorView& slots,
                      const TensorView& positions, float scale, const TensorView& selected,
                      const TensorView& counts, KeyAt key_at, ValueAt value_at) {
  const std::int64_t n = q.shape()[0];
  const std::int64_t heads = q.shape()[1];
  const std::int64_t dim = q.shape()[2];
  const std::int64_t group = heads / kv_heads;
  const auto* slot_ids = static_cast<const std::int32_t*>(slots.data());
  const auto* pos = static_cast<const std::int32_t*>(positions.data());
  const auto* query = static_cast<const float*>(q.data());
  auto* y = static_cast<float*>(out.data());
  for (std::int64_t t = 0; t < n; ++t) {
    if (slot_ids[t] < 0 || slot_ids[t] >= slot_count || pos[t] < 0 || pos[t] >= capacity) {
      return Status(StatusCode::kInvalidArgument, "slot " + std::to_string(slot_ids[t]) +
                                                      ", position " + std::to_string(pos[t]) +
                                                      " is outside the cache");
    }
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
        const std::int64_t at = slot_ids[t] * capacity + read[static_cast<std::size_t>(k)];
        float dot = 0.0f;
        for (std::int64_t i = 0; i < dim; ++i) {
          dot += qh[i] * key_at(at, kvh, i);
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
          const std::int64_t at = slot_ids[t] * capacity + read[static_cast<std::size_t>(k)];
          acc += scores[static_cast<std::size_t>(k)] * value_at(at, kvh, i);
        }
        yh[i] = acc / sum;
      }
    }
  }
  return Status::ok();
}

} // namespace cookillm::host
