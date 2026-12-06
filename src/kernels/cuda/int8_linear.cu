#include "core/cuda_check.hpp"
#include "kernels/cuda/int8_linear.hpp"
#include "kernels/cuda/launch.hpp"

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace cookillm::cuda {
namespace {

constexpr int kWarpsPerBlock = 8;
// Rows multiplied per pass over a weight row, each with its own accumulator in registers.
constexpr int kRowsPerPass = 4;

__device__ inline float warp_sum(float value) {
  for (int offset = 16; offset > 0; offset /= 2) {
    value += __shfl_xor_sync(0xffffffffu, value, offset);
  }
  return value;
}

// One warp per output feature. Lane l reads words l, l + 32, ... of the weight row, so a warp's
// loads of one step are adjacent, and multiplies each of its four weights into every row of the
// pass. Decode multiplies a handful of rows, so the weights are read once per kRowsPerPass rows
// and the activations come from cache.
__global__ void int8_linear_kernel(__nv_bfloat16* __restrict__ out,
                                   const __nv_bfloat16* __restrict__ in,
                                   const std::uint32_t* __restrict__ weight,
                                   const __half* __restrict__ scales, std::int64_t rows,
                                   std::int64_t in_features, std::int64_t out_features,
                                   int group_size) {
  const std::int64_t o = static_cast<std::int64_t>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / 32;
  if (o >= out_features) {
    return;
  }
  const int lane = static_cast<int>(threadIdx.x % 32);
  const std::int64_t words = in_features / 4;
  const std::uint32_t* w_row = weight + o * words;
  const __half* s_row = scales + o * (in_features / group_size);
  for (std::int64_t r0 = 0; r0 < rows; r0 += kRowsPerPass) {
    const int pass_rows = static_cast<int>(rows - r0 < kRowsPerPass ? rows - r0 : kRowsPerPass);
    float acc[kRowsPerPass] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (std::int64_t j = lane; j < words; j += 32) {
      const std::uint32_t word = w_row[j];
      // The scale as vLLM keeps it, a bf16 parameter.
      const float scale =
          __bfloat162float(__float2bfloat16_rn(__half2float(s_row[4 * j / group_size])));
      float w[4];
      for (int c = 0; c < 4; ++c) {
        const int q = static_cast<int>((word >> (8 * c)) & 0xFFu) - 128;
        w[c] = __bfloat162float(__float2bfloat16_rn(__fmul_rn(static_cast<float>(q), scale)));
      }
      for (int r = 0; r < pass_rows; ++r) {
        const __nv_bfloat16* x = in + (r0 + r) * in_features + 4 * j;
        for (int c = 0; c < 4; ++c) {
          acc[r] = __fmaf_rn(w[c], __bfloat162float(x[c]), acc[r]);
        }
      }
    }
    for (int r = 0; r < pass_rows; ++r) {
      const float sum = warp_sum(acc[r]);
      if (lane == 0) {
        out[(r0 + r) * out_features + o] = __float2bfloat16_rn(sum);
      }
    }
  }
}

} // namespace

Status int8_linear(CudaBackend& backend, const TensorView& out, const TensorView& in,
                   const Int8Linear& weights) {
  const std::int64_t rows = in.shape()[0];
  if (rows == 0) {
    return Status::ok();
  }
  const std::int64_t blocks = (weights.out_features + kWarpsPerBlock - 1) / kWarpsPerBlock;
  COOKILLM_RETURN_IF_ERROR(check_grid_x(blocks));
  int8_linear_kernel<<<static_cast<unsigned>(blocks), kWarpsPerBlock * 32, 0, backend.stream()>>>(
      static_cast<__nv_bfloat16*>(out.data()), static_cast<const __nv_bfloat16*>(in.data()),
      static_cast<const std::uint32_t*>(weights.weight.data()),
      static_cast<const __half*>(weights.scales.data()), rows, weights.in_features,
      weights.out_features, weights.group_size);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace cookillm::cuda
