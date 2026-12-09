#include "kernels/host/f32_matmul.hpp"

#include "core/half.hpp"

#include <cstdint>

namespace cookillm::host {

void f32_matmul(const TensorView& out, const TensorView& in, const TensorView& weight) {
  const std::int64_t n = in.shape()[0];
  const std::int64_t rows = weight.shape()[0];
  const std::int64_t cols = weight.shape()[1];
  const bool bf16 = weight.dtype() == DType::kBF16;
  const auto* x = static_cast<const float*>(in.data());
  auto* y = static_cast<float*>(out.data());
  for (std::int64_t t = 0; t < n; ++t) {
    for (std::int64_t r = 0; r < rows; ++r) {
      double sum = 0.0;
      for (std::int64_t c = 0; c < cols; ++c) {
        const float w =
            bf16
                ? bf16_bits_to_float(static_cast<const std::uint16_t*>(weight.data())[r * cols + c])
                : static_cast<const float*>(weight.data())[r * cols + c];
        sum += static_cast<double>(w) * x[t * cols + c];
      }
      y[t * out.strides()[0] + r] = static_cast<float>(sum);
    }
  }
}

} // namespace cookillm::host
