#include "kernels/host/attention.hpp"

#include "core/half.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace cookillm::host {
namespace {

Status out_of_range(const char* kernel, const std::string& what) {
  return Status(StatusCode::kOutOfRange, std::string(kernel) + ": " + what);
}

} // namespace

Status write_kv_cache(const TensorView& k_cache, const TensorView& v_cache, const TensorView& k,
                      const TensorView& v, const TensorView& slots) {
  const std::int64_t capacity = k_cache.shape()[0] * k_cache.shape()[1];
  const std::int64_t heads = k_cache.shape()[2];
  const std::int64_t head_dim = k_cache.shape()[3];
  const auto* slot = static_cast<const std::int32_t*>(slots.data());
  for (std::int64_t t = 0; t < slots.shape()[0]; ++t) {
    if (slot[t] >= capacity) {
      return out_of_range("write_kv_cache", "slot " + std::to_string(slot[t]) +
                                                " is beyond the cache's " +
                                                std::to_string(capacity));
    }
  }
  for (const auto& [cache, source] : {std::pair{&k_cache, &k}, std::pair{&v_cache, &v}}) {
    auto* destination = static_cast<std::uint16_t*>(cache->data());
    const auto* values = static_cast<const std::uint16_t*>(source->data());
    for (std::int64_t t = 0; t < slots.shape()[0]; ++t) {
      if (slot[t] < 0) {
        continue;
      }
      for (std::int64_t h = 0; h < heads; ++h) {
        const std::uint16_t* from = values + t * source->strides()[0] + h * source->strides()[1];
        std::copy_n(from, head_dim, destination + (slot[t] * heads + h) * head_dim);
      }
    }
  }
  return Status::ok();
}

Status paged_attention_decode(const TensorView& out, const TensorView& q, const TensorView& k_cache,
                              const TensorView& v_cache, const TensorView& block_tables,
                              const TensorView& context_lens, float scale) {
  constexpr const char* kName = "paged_attention_decode";
  const std::int64_t seqs = q.shape()[0];
  const std::int64_t heads = q.shape()[1];
  const std::int64_t head_dim = q.shape()[2];
  const std::int64_t blocks = k_cache.shape()[0];
  const std::int64_t block_size = k_cache.shape()[1];
  const std::int64_t kv_heads = k_cache.shape()[2];
  const std::int64_t max_blocks = block_tables.shape()[1];
  const std::int64_t group = heads / kv_heads;
  const auto* lengths = static_cast<const std::int32_t*>(context_lens.data());
  const auto* tables = static_cast<const std::int32_t*>(block_tables.data());
  const auto* queries = static_cast<const std::uint16_t*>(q.data());
  const auto* keys = static_cast<const std::uint16_t*>(k_cache.data());
  const auto* values = static_cast<const std::uint16_t*>(v_cache.data());
  auto* result = static_cast<std::uint16_t*>(out.data());

  std::vector<float> scores;
  std::vector<float> sum(static_cast<std::size_t>(head_dim));
  for (std::int64_t s = 0; s < seqs; ++s) {
    const std::int64_t length = lengths[s];
    if (length < 1 || length > max_blocks * block_size) {
      return out_of_range(kName, "context length " + std::to_string(length) + " of sequence " +
                                     std::to_string(s) + " is outside 1.." +
                                     std::to_string(max_blocks * block_size));
    }
    const std::int32_t* table = tables + s * max_blocks;
    for (std::int64_t b = 0; b < (length + block_size - 1) / block_size; ++b) {
      if (table[b] < 0 || table[b] >= blocks) {
        return out_of_range(kName, "block " + std::to_string(table[b]) + " of sequence " +
                                       std::to_string(s) + " is outside the cache");
      }
    }
    // The cache position of the key and value head kv for token i.
    auto cached = [&](std::int64_t i, std::int64_t kv) {
      return ((table[i / block_size] * block_size + i % block_size) * kv_heads + kv) * head_dim;
    };
    for (std::int64_t h = 0; h < heads; ++h) {
      const std::int64_t kv = h / group;
      const std::uint16_t* query = queries + (s * heads + h) * head_dim;
      scores.assign(static_cast<std::size_t>(length), 0.0f);
      float max_score = -std::numeric_limits<float>::infinity();
      for (std::int64_t i = 0; i < length; ++i) {
        const std::uint16_t* key = keys + cached(i, kv);
        float dot = 0.0f;
        for (std::int64_t d = 0; d < head_dim; ++d) {
          dot += bf16_bits_to_float(query[d]) * bf16_bits_to_float(key[d]);
        }
        scores[static_cast<std::size_t>(i)] = dot * scale;
        max_score = std::max(max_score, dot * scale);
      }
      float total = 0.0f;
      std::fill(sum.begin(), sum.end(), 0.0f);
      for (std::int64_t i = 0; i < length; ++i) {
        const float weight = std::exp(scores[static_cast<std::size_t>(i)] - max_score);
        total += weight;
        const std::uint16_t* value = values + cached(i, kv);
        for (std::int64_t d = 0; d < head_dim; ++d) {
          sum[static_cast<std::size_t>(d)] += weight * bf16_bits_to_float(value[d]);
        }
      }
      std::uint16_t* destination = result + (s * heads + h) * head_dim;
      for (std::int64_t d = 0; d < head_dim; ++d) {
        destination[d] = float_to_bf16_bits(sum[static_cast<std::size_t>(d)] / total);
      }
    }
  }
  return Status::ok();
}

} // namespace cookillm::host
