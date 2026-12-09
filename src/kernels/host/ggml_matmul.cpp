#include "kernels/host/ggml_matmul.hpp"

#include "kernels/ggml_matvec.hpp"
#include "kernels/host/ggml_matvec.hpp"

#include <cstdint>
#include <cstring>
#include <vector>

namespace cookillm::host {
namespace {

constexpr std::int64_t kQ8_1Values = 32;

// The q8_1 form of the contiguous F32 activations `in`, whose last dimension holds the values of
// a row: U8 of the same leading shape, each row cols / 32 * 36 bytes.
struct Quantized {
  std::vector<std::uint8_t> bytes;
  TensorView view;
};

Quantized quantized(const TensorView& in) {
  const int last = in.rank() - 1;
  const std::int64_t cols = in.shape()[last];
  const std::int64_t rows = in.numel() / cols;
  const std::int64_t row_bytes = cols / kQ8_1Values * kQ8_1BlockBytes;
  Quantized q;
  q.bytes.resize(static_cast<std::size_t>(rows * row_bytes));
  const TensorView flat =
      TensorView::contiguous(q.bytes.data(), DType::kU8, Dims({rows, row_bytes}), Device::kHost)
          .value();
  quantize_q8_1_output(flat, in);
  std::vector<std::int64_t> shape(in.shape().values().begin(), in.shape().values().end() - 1);
  shape.push_back(row_bytes);
  q.view =
      TensorView::contiguous(q.bytes.data(), DType::kU8, Dims::from(shape).value(), Device::kHost)
          .value();
  return q;
}

// Runs `product` into a contiguous copy of `out`'s shape and copies its rows into `out`, whose
// rows may be spaced apart.
template <typename Product> void into_rows(const TensorView& out, Product&& product) {
  const std::int64_t n = out.shape()[0];
  const std::int64_t rows = out.shape()[1];
  std::vector<float> result(static_cast<std::size_t>(n * rows));
  product(TensorView::contiguous(result.data(), DType::kF32, out.shape(), Device::kHost).value());
  for (std::int64_t i = 0; i < n; ++i) {
    std::memcpy(static_cast<float*>(out.data()) + i * out.strides()[0], result.data() + i * rows,
                static_cast<std::size_t>(rows) * sizeof(float));
  }
}

} // namespace

void ggml_matmul(const TensorView& out, const TensorView& weights, GgmlType type,
                 const TensorView& in) {
  const Quantized q = quantized(in);
  into_rows(out, [&](const TensorView& result) { ggml_matvec(result, weights, type, q.view); });
}

void ggml_matmul_glu(const TensorView& out, const TensorView& gate, const TensorView& up,
                     GgmlType type, const TensorView& in) {
  const Quantized q = quantized(in);
  ggml_matvec_glu(out, gate, up, type, q.view);
}

void ggml_matmul_experts(const TensorView& out, const TensorView& weights, GgmlType type,
                         const TensorView& in, const TensorView& ids) {
  const Quantized q = quantized(in);
  ggml_matvec_experts(out, weights, type, q.view, ids);
}

void ggml_matmul_experts_glu(const TensorView& out, const TensorView& gate, const TensorView& up,
                             GgmlType type, const TensorView& in, const TensorView& ids) {
  const Quantized q = quantized(in);
  ggml_matvec_experts_glu(out, gate, up, type, q.view, ids);
}

} // namespace cookillm::host
