#include "core/cuda_check.hpp"
#include "kernels/cuda/embedding.hpp"
#include "kernels/cuda/launch.hpp"

#include <cstdint>

#include <cuda_bf16.h>

namespace cookillm::cuda {
namespace {

// One block per token; each thread expands packed words of four values that share one scale.
__global__ void embed_int8_kernel(__nv_bfloat16* __restrict__ out,
                                  const std::int32_t* __restrict__ ids,
                                  const std::uint32_t* __restrict__ words,
                                  const __nv_bfloat16* __restrict__ scales, std::int64_t vocab,
                                  std::int64_t hidden, int group_size) {
  const std::int64_t row = ids[blockIdx.x];
  __nv_bfloat16* row_out = out + static_cast<std::int64_t>(blockIdx.x) * hidden;
  const std::int64_t words_per_row = hidden / 4;
  if (row < 0 || row >= vocab) {
    for (std::int64_t j = threadIdx.x; j < hidden; j += blockDim.x) {
      row_out[j] = __float2bfloat16_rn(__int_as_float(0x7fc00000));
    }
    return;
  }
  const std::uint32_t* row_words = words + row * words_per_row;
  const __nv_bfloat16* row_scales = scales + row * (hidden / group_size);
  for (std::int64_t w = threadIdx.x; w < words_per_row; w += blockDim.x) {
    const std::uint32_t word = row_words[w];
    const float scale = __bfloat162float(row_scales[(w * 4) / group_size]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int q = static_cast<int>((word >> (8 * i)) & 0xFFu) - 128;
      row_out[w * 4 + i] = __float2bfloat16_rn(static_cast<float>(q) * scale);
    }
  }
}

// One block per token.
__global__ void embed_bf16_f32_kernel(float* __restrict__ out, const std::int32_t* ids,
                                      const __nv_bfloat16* __restrict__ table, std::int64_t vocab,
                                      std::int64_t hidden) {
  const std::int64_t row = ids[blockIdx.x];
  float* row_out = out + static_cast<std::int64_t>(blockIdx.x) * hidden;
  const bool valid = row >= 0 && row < vocab;
  for (std::int64_t j = threadIdx.x; j < hidden; j += blockDim.x) {
    row_out[j] = valid ? __bfloat162float(table[row * hidden + j]) : __int_as_float(0x7fc00000);
  }
}

} // namespace

Status embed_int8(CudaBackend& backend, const TensorView& out, const TensorView& ids,
                  const TensorView& table, const TensorView& scales, int group_size) {
  const std::int64_t tokens = ids.shape()[0];
  if (tokens == 0) {
    return Status::ok();
  }
  COOKILLM_RETURN_IF_ERROR(check_grid_x(tokens));
  embed_int8_kernel<<<static_cast<unsigned>(tokens), 256, 0, backend.stream()>>>(
      static_cast<__nv_bfloat16*>(out.data()), static_cast<const std::int32_t*>(ids.data()),
      static_cast<const std::uint32_t*>(table.data()),
      static_cast<const __nv_bfloat16*>(scales.data()), table.shape()[0], out.shape()[1],
      group_size);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

Status embed_bf16_f32(CudaBackend& backend, const TensorView& out, const TensorView& ids,
                      const TensorView& table) {
  const std::int64_t tokens = ids.shape()[0];
  if (tokens == 0) {
    return Status::ok();
  }
  COOKILLM_RETURN_IF_ERROR(check_grid_x(tokens));
  embed_bf16_f32_kernel<<<static_cast<unsigned>(tokens), 256, 0, backend.stream()>>>(
      static_cast<float*>(out.data()), static_cast<const std::int32_t*>(ids.data()),
      static_cast<const __nv_bfloat16*>(table.data()), table.shape()[0], table.shape()[1]);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace cookillm::cuda
