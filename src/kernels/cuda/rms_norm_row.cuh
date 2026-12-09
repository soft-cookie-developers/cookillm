#pragma once

// The RMSNorm of one row by one thread block, shared by the kernels that norm rows so that they
// norm them the same way: dst = row / sqrt(mean(row^2) + eps) * weight, in float32.

#include "kernels/cuda/block_reduce.cuh"
#include "kernels/cuda/ggml/quantize_q8_1.cuh"

#include <cstdint>

namespace cookillm::cuda {

// Threads per block for rows of `dim` values: a multiple of 32, at most 1024.
inline unsigned rms_norm_threads(std::int64_t dim) {
  const std::int64_t threads = (dim + 31) / 32 * 32;
  return static_cast<unsigned>(threads < 1024 ? threads : 1024);
}

// 1 / sqrt(mean(row^2) + eps). Thread i reads the values i, i + blockDim.x, ... Every thread of
// the block calls it.
__device__ inline float inverse_rms(const float* row, std::int64_t dim, float eps) {
  float sum = 0.0f;
  for (std::int64_t i = threadIdx.x; i < dim; i += blockDim.x) {
    sum += row[i] * row[i];
  }
  return rsqrtf(block_sum(sum) / static_cast<float>(dim) + eps);
}

// Norms `row` into `dst`, thread i writing only the values it read, so dst may be row. With q8,
// dst's values are also quantized to q8_1 into q8, value i of dst being value at + i of the
// quantized activations; dim and at are then multiples of 32, so each warp holds one block.
__device__ inline void rms_norm_row(float* dst, ::block_q8_1* q8, std::int64_t at, const float* row,
                                    const float* __restrict__ weight, std::int64_t dim, float eps) {
  const float inv = inverse_rms(row, dim, eps);
  for (std::int64_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float value = row[i] * inv * weight[i];
    dst[i] = value;
    if (q8 != nullptr) {
      ggml::quantize_q8_1_lane(value, &q8[(at + i) / QK8_1], static_cast<int>((at + i) % QK8_1));
    }
  }
}

} // namespace cookillm::cuda
