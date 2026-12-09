#include "kernels/host/ggml_matvec.hpp"

#include "core/half.hpp"
#include "kernels/host/ggml_dequant.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace cookillm::host {
namespace {

constexpr std::int64_t kQ8_1Values = 32;
constexpr std::int64_t kQ8_1Bytes = 36; // binary16 d, binary16 d * sum(q), 32 int8 quants

// The dot product of one weight row, dequantized to float, with one q8_1 activation row: the sum
// over blocks of d times the block's dot product, accumulated in double and rounded once.
float dot_q8_1(const std::vector<float>& weights, const std::uint8_t* q8_1, std::int64_t cols) {
  double acc = 0.0;
  for (std::int64_t b = 0; b < cols / kQ8_1Values; ++b) {
    const std::uint8_t* block = q8_1 + b * kQ8_1Bytes;
    std::uint16_t d_bits = 0;
    std::memcpy(&d_bits, block, sizeof(d_bits));
    const auto* q = reinterpret_cast<const std::int8_t*>(block + 4);
    double sum = 0.0;
    for (std::int64_t i = 0; i < kQ8_1Values; ++i) {
      sum += static_cast<double>(weights[static_cast<std::size_t>(b * kQ8_1Values + i)]) * q[i];
    }
    acc += static_cast<double>(f16_bits_to_float(d_bits)) * sum;
  }
  return static_cast<float>(acc);
}

// One weight row of `type` (row_bytes bytes at `row`) to float.
void dequantize_row(const std::uint8_t* row, std::int64_t row_bytes, std::int64_t cols,
                    GgmlType type, std::vector<float>& values) {
  values.resize(static_cast<std::size_t>(cols));
  const TensorView out =
      TensorView::contiguous(values.data(), DType::kF32, Dims({1, cols}), Device::kHost).value();
  const TensorView blocks = TensorView::contiguous(const_cast<std::uint8_t*>(row), DType::kU8,
                                                   Dims({1, row_bytes}), Device::kHost)
                                .value();
  dequantize_ggml(out, blocks, type);
}

// up * silu(gate), from the two products, in double and rounded once.
float swiglu(float gate, float up) {
  const double g = gate;
  return static_cast<float>(static_cast<double>(up) * (g / (1.0 + std::exp(-g))));
}

} // namespace

namespace {

void quantize_rows(std::uint8_t* y, const float* x, std::int64_t rows, std::int64_t cols) {
  for (std::int64_t r = 0; r < rows; ++r) {
    for (std::int64_t b = 0; b < cols / kQ8_1Values; ++b) {
      const float* xb = x + r * cols + b * kQ8_1Values;
      std::uint8_t* block = y + (r * (cols / kQ8_1Values) + b) * kQ8_1Bytes;
      float amax = 0.0f;
      for (std::int64_t i = 0; i < kQ8_1Values; ++i) {
        amax = std::fmax(amax, std::fabs(xb[i]));
      }
      const float d = amax / 127.0f;
      int sum = 0;
      for (std::int64_t i = 0; i < kQ8_1Values; ++i) {
        const auto q = static_cast<std::int8_t>(amax == 0.0f ? 0.0f : std::round(xb[i] / d));
        block[4 + i] = static_cast<std::uint8_t>(q);
        sum += q;
      }
      const std::uint16_t ds[2] = {float_to_f16_bits(d),
                                   float_to_f16_bits(d * static_cast<float>(sum))};
      std::memcpy(block, ds, sizeof(ds));
    }
  }
}

} // namespace

void quantize_q8_1(const TensorView& out, const TensorView& in) {
  quantize_rows(static_cast<std::uint8_t*>(out.data()), static_cast<const float*>(in.data()),
                in.shape()[0], in.shape()[1]);
}

void quantize_q8_1_output(const TensorView& q8, const TensorView& values) {
  if (q8.rank() == 0) {
    return;
  }
  quantize_rows(static_cast<std::uint8_t*>(q8.data()), static_cast<const float*>(values.data()),
                q8.shape()[0], q8.shape()[1] / kQ8_1Bytes * kQ8_1Values);
}

void ggml_matvec(const TensorView& out, const TensorView& weights, GgmlType type,
                 const TensorView& in) {
  const std::int64_t ncols = out.shape()[0];
  const std::int64_t nrows = out.shape()[1];
  const std::int64_t row_bytes = weights.shape()[1];
  const std::int64_t cols = in.shape()[1] / kQ8_1Bytes * kQ8_1Values;
  const auto* w = static_cast<const std::uint8_t*>(weights.data());
  const auto* x = static_cast<const std::uint8_t*>(in.data());
  auto* y = static_cast<float*>(out.data());
  std::vector<float> row;
  for (std::int64_t r = 0; r < nrows; ++r) {
    dequantize_row(w + r * row_bytes, row_bytes, cols, type, row);
    for (std::int64_t c = 0; c < ncols; ++c) {
      y[c * nrows + r] = dot_q8_1(row, x + c * in.shape()[1], cols);
    }
  }
}

void ggml_matvec_experts(const TensorView& out, const TensorView& weights, GgmlType type,
                         const TensorView& in, const TensorView& ids) {
  const std::int64_t tokens = out.shape()[0];
  const std::int64_t slots = out.shape()[1];
  const std::int64_t nrows = out.shape()[2];
  const std::int64_t row_bytes = weights.shape()[2];
  const std::int64_t n_in = in.shape()[1];
  const std::int64_t in_bytes = in.shape()[2];
  const std::int64_t cols = in_bytes / kQ8_1Bytes * kQ8_1Values;
  const auto* w = static_cast<const std::uint8_t*>(weights.data());
  const auto* x = static_cast<const std::uint8_t*>(in.data());
  const auto* id = static_cast<const std::int32_t*>(ids.data());
  auto* y = static_cast<float*>(out.data());
  std::vector<float> row;
  for (std::int64_t t = 0; t < tokens; ++t) {
    for (std::int64_t s = 0; s < slots; ++s) {
      float* dst = y + (t * slots + s) * nrows;
      const std::int32_t expert = id[t * slots + s];
      if (expert < 0) {
        std::fill(dst, dst + nrows, 0.0f);
        continue;
      }
      const std::uint8_t* activations = x + (t * n_in + s % n_in) * in_bytes;
      const std::uint8_t* matrix = w + static_cast<std::int64_t>(expert) * nrows * row_bytes;
      for (std::int64_t r = 0; r < nrows; ++r) {
        dequantize_row(matrix + r * row_bytes, row_bytes, cols, type, row);
        dst[r] = dot_q8_1(row, activations, cols);
      }
    }
  }
}

void ggml_matvec_glu(const TensorView& out, const TensorView& gate, const TensorView& up,
                     GgmlType type, const TensorView& in) {
  const std::int64_t ncols = out.shape()[0];
  const std::int64_t nrows = out.shape()[1];
  const std::int64_t row_bytes = gate.shape()[1];
  const std::int64_t cols = in.shape()[1] / kQ8_1Bytes * kQ8_1Values;
  const auto* g = static_cast<const std::uint8_t*>(gate.data());
  const auto* u = static_cast<const std::uint8_t*>(up.data());
  const auto* x = static_cast<const std::uint8_t*>(in.data());
  auto* y = static_cast<float*>(out.data());
  std::vector<float> gate_row;
  std::vector<float> up_row;
  for (std::int64_t r = 0; r < nrows; ++r) {
    dequantize_row(g + r * row_bytes, row_bytes, cols, type, gate_row);
    dequantize_row(u + r * row_bytes, row_bytes, cols, type, up_row);
    for (std::int64_t c = 0; c < ncols; ++c) {
      const std::uint8_t* activations = x + c * in.shape()[1];
      y[c * nrows + r] =
          swiglu(dot_q8_1(gate_row, activations, cols), dot_q8_1(up_row, activations, cols));
    }
  }
}

void ggml_matvec_experts_glu(const TensorView& out, const TensorView& gate, const TensorView& up,
                             GgmlType type, const TensorView& in, const TensorView& ids) {
  const std::int64_t tokens = out.shape()[0];
  const std::int64_t slots = out.shape()[1];
  const std::int64_t nrows = out.shape()[2];
  const std::int64_t row_bytes = gate.shape()[2];
  const std::int64_t n_in = in.shape()[1];
  const std::int64_t in_bytes = in.shape()[2];
  const std::int64_t cols = in_bytes / kQ8_1Bytes * kQ8_1Values;
  const auto* g = static_cast<const std::uint8_t*>(gate.data());
  const auto* u = static_cast<const std::uint8_t*>(up.data());
  const auto* x = static_cast<const std::uint8_t*>(in.data());
  const auto* id = static_cast<const std::int32_t*>(ids.data());
  auto* y = static_cast<float*>(out.data());
  std::vector<float> gate_row;
  std::vector<float> up_row;
  for (std::int64_t t = 0; t < tokens; ++t) {
    for (std::int64_t s = 0; s < slots; ++s) {
      float* dst = y + (t * slots + s) * nrows;
      const std::int32_t expert = id[t * slots + s];
      if (expert < 0) {
        std::fill(dst, dst + nrows, 0.0f);
        continue;
      }
      const std::uint8_t* activations = x + (t * n_in + s % n_in) * in_bytes;
      const std::int64_t matrix = static_cast<std::int64_t>(expert) * nrows * row_bytes;
      for (std::int64_t r = 0; r < nrows; ++r) {
        dequantize_row(g + matrix + r * row_bytes, row_bytes, cols, type, gate_row);
        dequantize_row(u + matrix + r * row_bytes, row_bytes, cols, type, up_row);
        dst[r] = swiglu(dot_q8_1(gate_row, activations, cols), dot_q8_1(up_row, activations, cols));
      }
    }
  }
}

} // namespace cookillm::host
