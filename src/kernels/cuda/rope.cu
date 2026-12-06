#include "core/cuda_check.hpp"
#include "kernels/cuda/launch.hpp"
#include "kernels/cuda/rope.hpp"

#include <cstdint>

#include <cuda_bf16.h>

namespace cookillm::cuda {
namespace {

// One block per token, one thread per frequency; each thread rotates its pair in every head. The
// table travels by value in the kernel parameters.
__global__ void rope_kernel(__nv_bfloat16* __restrict__ x, std::int64_t token_stride,
                            std::int64_t head_stride, std::int64_t heads,
                            const std::int32_t* __restrict__ positions, RopeTable table) {
  const int j = threadIdx.x;
  const std::int64_t t = blockIdx.x;
  // A single correctly rounded product, as torch's float32 matmul of positions and frequencies.
  const float angle =
      __fmul_rn(static_cast<float>(positions[t * 3 + table.axis[j]]), table.inv_freq[j]);
  float s = 0.0f;
  float c = 0.0f;
  sincosf(angle, &s, &c);
  for (std::int64_t h = 0; h < heads; ++h) {
    __nv_bfloat16* head = x + t * token_stride + h * head_stride;
    const float a = __bfloat162float(head[j]);
    const float b = __bfloat162float(head[j + table.pairs]);
    head[j] = __float2bfloat16_rn(__fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s)));
    head[j + table.pairs] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(b, c), __fmul_rn(a, s)));
  }
}

} // namespace

Status apply_rope(CudaBackend& backend, const TensorView& x, const TensorView& positions,
                  const RopeTable& table) {
  const std::int64_t tokens = x.shape()[0];
  if (tokens == 0 || x.shape()[1] == 0) {
    return Status::ok();
  }
  COOKILLM_RETURN_IF_ERROR(check_grid_x(tokens));
  rope_kernel<<<static_cast<unsigned>(tokens), static_cast<unsigned>(table.pairs), 0,
                backend.stream()>>>(static_cast<__nv_bfloat16*>(x.data()), x.strides()[0],
                                    x.strides()[1], x.shape()[1],
                                    static_cast<const std::int32_t*>(positions.data()), table);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace cookillm::cuda
