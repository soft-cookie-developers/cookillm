#include "core/cuda_check.hpp"
#include "kernels/cuda/dequant_int4.hpp"

#include <cstdint>

#include <cuda_fp16.h>

namespace cookillm::cuda {
namespace {

// One thread per packed word: eight output values that share one scale.
__global__ void dequantize_int4_kernel(float* __restrict__ out,
                                       const std::uint32_t* __restrict__ words,
                                       const __half* __restrict__ scales, std::int64_t rows,
                                       std::int64_t words_per_row, std::int64_t groups_per_row,
                                       int group_size) {
  const std::int64_t total = rows * words_per_row;
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < total; index += stride) {
    const std::int64_t r = index / words_per_row;
    const std::int64_t w = index % words_per_row;
    const std::uint32_t word = words[index];
    const float scale = __half2float(scales[r * groups_per_row + (w * 8) / group_size]);
    float* destination = out + index * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int q = static_cast<int>((word >> (4 * i)) & 0xFu) - 8;
      destination[i] = static_cast<float>(q) * scale;
    }
  }
}

} // namespace

Status dequantize_int4(CudaBackend& backend, const TensorView& out, const TensorView& packed,
                       const TensorView& scales, int group_size) {
  const std::int64_t rows = out.shape()[0];
  const std::int64_t cols = out.shape()[1];
  const std::int64_t total_words = rows * (cols / 8);
  if (total_words == 0) {
    return Status::ok();
  }
  constexpr int kThreads = 256;
  // Enough blocks to fill the GPU; the grid-stride loop covers the rest.
  const std::int64_t wanted = (total_words + kThreads - 1) / kThreads;
  const int blocks = static_cast<int>(wanted < 65535 ? wanted : 65535);

  dequantize_int4_kernel<<<blocks, kThreads, 0, backend.stream()>>>(
      static_cast<float*>(out.data()), static_cast<const std::uint32_t*>(packed.data()),
      static_cast<const __half*>(scales.data()), rows, cols / 8, cols / group_size, group_size);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace cookillm::cuda
