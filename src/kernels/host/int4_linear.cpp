#include "kernels/host/int4_linear.hpp"

#include "core/half.hpp"

#include <cstdint>
#include <vector>

namespace cookillm::host {
namespace {

// One output feature's weights the way Marlin multiplies them: q * scale, with the f16 scale
// rounded to bf16 and the product rounded to bf16. The scale is converted once per group.
void dequantize_row(const std::uint32_t* words, const std::uint16_t* scale_bits,
                    std::int64_t in_features, std::int64_t group_size, float* w_row) {
  const std::int64_t groups = in_features / group_size;
  for (std::int64_t g = 0; g < groups; ++g) {
    const float scale = bf16_bits_to_float(float_to_bf16_bits(f16_bits_to_float(scale_bits[g])));
    for (std::int64_t i = g * group_size; i < (g + 1) * group_size; ++i) {
      const int q = static_cast<int>((words[i / 8] >> (4 * (i % 8))) & 0xFu) - 8;
      w_row[i] = bf16_bits_to_float(float_to_bf16_bits(static_cast<float>(q) * scale));
    }
  }
}

// The packed layout: each output feature's row is unpacked once per call.
void int4_linear_packed(const TensorView& out, const TensorView& in, const Int4Linear& weights) {
  const std::int64_t rows = in.shape()[0];
  const std::int64_t in_features = weights.in_features;
  const std::int64_t out_features = weights.out_features;
  const std::int64_t groups = in_features / weights.group_size;

  const auto* x = static_cast<const std::uint16_t*>(in.data());
  const auto* words = static_cast<const std::uint32_t*>(weights.weight.data());
  const auto* scale_bits = static_cast<const std::uint16_t*>(weights.scales.data());
  auto* y = static_cast<std::uint16_t*>(out.data());

  std::vector<float> w_row(static_cast<std::size_t>(in_features));
  for (std::int64_t o = 0; o < out_features; ++o) {
    dequantize_row(words + o * (in_features / 8), scale_bits + o * groups, in_features,
                   weights.group_size, w_row.data());
    for (std::int64_t r = 0; r < rows; ++r) {
      float sum = 0.0f;
      for (std::int64_t i = 0; i < in_features; ++i) {
        sum += bf16_bits_to_float(x[r * in_features + i]) * w_row[static_cast<std::size_t>(i)];
      }
      y[r * out_features + o] = float_to_bf16_bits(sum);
    }
  }
}

// The dequantized layout: the same products in the same order, so the same bits.
void int4_linear_dequantized(const TensorView& out, const TensorView& in,
                             const Int4Linear& weights) {
  const std::int64_t rows = in.shape()[0];
  const std::int64_t in_features = weights.in_features;
  const std::int64_t out_features = weights.out_features;

  const auto* x = static_cast<const std::uint16_t*>(in.data());
  const auto* w = static_cast<const std::uint16_t*>(weights.weight.data());
  auto* y = static_cast<std::uint16_t*>(out.data());

  for (std::int64_t o = 0; o < out_features; ++o) {
    const std::uint16_t* w_row = w + o * in_features;
    for (std::int64_t r = 0; r < rows; ++r) {
      float sum = 0.0f;
      for (std::int64_t i = 0; i < in_features; ++i) {
        sum += bf16_bits_to_float(x[r * in_features + i]) * bf16_bits_to_float(w_row[i]);
      }
      y[r * out_features + o] = float_to_bf16_bits(sum);
    }
  }
}

} // namespace

void dequantize_int4_linear(const TensorView& out, const TensorView& packed,
                            const TensorView& scales, int group_size) {
  const std::int64_t out_features = out.shape()[0];
  const std::int64_t in_features = out.shape()[1];
  const std::int64_t groups = in_features / group_size;

  const auto* words = static_cast<const std::uint32_t*>(packed.data());
  const auto* scale_bits = static_cast<const std::uint16_t*>(scales.data());
  auto* result = static_cast<std::uint16_t*>(out.data());

  std::vector<float> w_row(static_cast<std::size_t>(in_features));
  for (std::int64_t o = 0; o < out_features; ++o) {
    dequantize_row(words + o * (in_features / 8), scale_bits + o * groups, in_features, group_size,
                   w_row.data());
    for (std::int64_t i = 0; i < in_features; ++i) {
      // Already a bf16 value, so this conversion is exact.
      result[o * in_features + i] = float_to_bf16_bits(w_row[static_cast<std::size_t>(i)]);
    }
  }
}

void int4_linear(const TensorView& out, const TensorView& in, const Int4Linear& weights) {
  if (weights.weight.dtype() == DType::kBF16) {
    int4_linear_dequantized(out, in, weights);
  } else {
    int4_linear_packed(out, in, weights);
  }
}

} // namespace cookillm::host
