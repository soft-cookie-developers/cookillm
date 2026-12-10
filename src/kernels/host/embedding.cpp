#include "kernels/host/embedding.hpp"

#include "core/half.hpp"

#include <cstdint>
#include <limits>

namespace cookillm::host {

void embed_int8(const TensorView& out, const TensorView& ids, const TensorView& table,
                const TensorView& scales, int group_size) {
  const std::int64_t tokens = ids.shape()[0];
  const std::int64_t vocab = table.shape()[0];
  const std::int64_t hidden = out.shape()[1];
  const std::int64_t groups = hidden / group_size;
  const auto* id = static_cast<const std::int32_t*>(ids.data());
  const auto* words = static_cast<const std::uint32_t*>(table.data());
  const auto* scale_bits = static_cast<const std::uint16_t*>(scales.data());
  auto* y = static_cast<std::uint16_t*>(out.data());

  const std::uint16_t nan = float_to_bf16_bits(std::numeric_limits<float>::quiet_NaN());
  for (std::int64_t t = 0; t < tokens; ++t) {
    std::uint16_t* row_out = y + t * hidden;
    const std::int64_t row = id[t];
    if (row < 0 || row >= vocab) {
      for (std::int64_t j = 0; j < hidden; ++j) {
        row_out[j] = nan;
      }
      continue;
    }
    for (std::int64_t j = 0; j < hidden; ++j) {
      const std::uint32_t word = words[row * (hidden / 4) + j / 4];
      const int q = static_cast<int>((word >> (8 * (j % 4))) & 0xFFu) - 128;
      const float scale = bf16_bits_to_float(scale_bits[row * groups + j / group_size]);
      row_out[j] = float_to_bf16_bits(static_cast<float>(q) * scale);
    }
  }
}

void embed_bf16_f32(const TensorView& out, const TensorView& ids, const TensorView& table) {
  const std::int64_t tokens = ids.shape()[0];
  const std::int64_t vocab = table.shape()[0];
  const std::int64_t hidden = table.shape()[1];
  const auto* id = static_cast<const std::int32_t*>(ids.data());
  const auto* rows = static_cast<const std::uint16_t*>(table.data());
  auto* y = static_cast<float*>(out.data());
  for (std::int64_t t = 0; t < tokens; ++t) {
    const std::int64_t row = id[t];
    for (std::int64_t j = 0; j < hidden; ++j) {
      y[t * hidden + j] = row < 0 || row >= vocab ? std::numeric_limits<float>::quiet_NaN()
                                                  : bf16_bits_to_float(rows[row * hidden + j]);
    }
  }
}

} // namespace cookillm::host
