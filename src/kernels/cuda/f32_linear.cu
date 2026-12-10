#include "core/cuda_check.hpp"
#include "kernels/cuda/f32_linear.hpp"
#include "kernels/cuda/launch.hpp"
#include "kernels/f32_linear.hpp"

#include <cstdint>

#include <cuda_bf16.h>

namespace cookillm::cuda {
namespace {

constexpr int kRowsPerBlock = 4;

__device__ inline float widen(float w) {
  return w;
}
__device__ inline float widen(__nv_bfloat16 w) {
  return __bfloat162float(w);
}

// One warp per weight row; each lane sums every 32nd column for all n activation rows at once,
// so the row is read once.
template <typename W>
__global__ void f32_linear_kernel(float* __restrict__ out, const float* __restrict__ in,
                                  const W* __restrict__ weight, std::int64_t rows,
                                  std::int64_t cols, int n) {
  const std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * kRowsPerBlock + threadIdx.x / 32;
  if (row >= rows) {
    return;
  }
  const int lane = threadIdx.x % 32;
  float sums[kF32LinearMaxCols] = {};
  const W* w = weight + row * cols;
  for (std::int64_t c = lane; c < cols; c += 32) {
    const float wc = widen(w[c]);
    for (int t = 0; t < n; ++t) {
      sums[t] += wc * in[t * cols + c];
    }
  }
  for (int t = 0; t < n; ++t) {
    float s = sums[t];
    for (int offset = 16; offset > 0; offset /= 2) {
      s += __shfl_xor_sync(0xffffffffu, s, offset);
    }
    if (lane == 0) {
      out[t * rows + row] = s;
    }
  }
}

} // namespace

Status f32_linear(CudaBackend& backend, const TensorView& out, const TensorView& in,
                  const TensorView& weight) {
  const std::int64_t n = in.shape()[0];
  const std::int64_t rows = weight.shape()[0];
  const std::int64_t cols = weight.shape()[1];
  if (n == 0 || rows == 0) {
    return Status::ok();
  }
  const std::int64_t blocks = (rows + kRowsPerBlock - 1) / kRowsPerBlock;
  COOKILLM_RETURN_IF_ERROR(check_grid_x(blocks));
  const auto grid = static_cast<unsigned>(blocks);
  if (weight.dtype() == DType::kBF16) {
    f32_linear_kernel<<<grid, kRowsPerBlock * 32, 0, backend.stream()>>>(
        static_cast<float*>(out.data()), static_cast<const float*>(in.data()),
        static_cast<const __nv_bfloat16*>(weight.data()), rows, cols, static_cast<int>(n));
  } else {
    f32_linear_kernel<<<grid, kRowsPerBlock * 32, 0, backend.stream()>>>(
        static_cast<float*>(out.data()), static_cast<const float*>(in.data()),
        static_cast<const float*>(weight.data()), rows, cols, static_cast<int>(n));
  }
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace cookillm::cuda
