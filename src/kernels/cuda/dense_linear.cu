#include "core/cuda_check.hpp"
#include "kernels/cuda/dense_linear.hpp"
#include "kernels/cuda/launch.hpp"

#include <cstdint>

#include <cuda_bf16.h>

namespace cookillm::cuda {
namespace {

constexpr int kWarpsPerBlock = 8;

// One warp per output element: the lanes stride over the inputs and their sums meet in a shuffle
// reduction. For the narrow projections this serves, one pass over the weights is the whole cost.
__global__ void bf16_linear_kernel(__nv_bfloat16* __restrict__ out,
                                   const __nv_bfloat16* __restrict__ in,
                                   const __nv_bfloat16* __restrict__ weight, std::int64_t rows,
                                   std::int64_t inputs, std::int64_t outputs) {
  const std::int64_t element =
      static_cast<std::int64_t>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / 32;
  if (element >= rows * outputs) {
    return;
  }
  const std::int64_t r = element / outputs;
  const std::int64_t o = element % outputs;
  const __nv_bfloat16* x = in + r * inputs;
  const __nv_bfloat16* w = weight + o * inputs;
  float sum = 0.0f;
  for (std::int64_t i = threadIdx.x % 32; i < inputs; i += 32) {
    sum = __fadd_rn(sum, __fmul_rn(__bfloat162float(x[i]), __bfloat162float(w[i])));
  }
  for (int offset = 16; offset > 0; offset /= 2) {
    sum += __shfl_xor_sync(0xffffffffu, sum, offset);
  }
  if (threadIdx.x % 32 == 0) {
    out[element] = __float2bfloat16_rn(sum);
  }
}

} // namespace

Status bf16_linear(CudaBackend& backend, const TensorView& out, const TensorView& in,
                   const TensorView& weight) {
  const std::int64_t rows = in.shape()[0];
  const std::int64_t inputs = in.shape()[1];
  const std::int64_t outputs = weight.shape()[0];
  const std::int64_t elements = rows * outputs;
  if (elements == 0) {
    return Status::ok();
  }
  const std::int64_t blocks = (elements + kWarpsPerBlock - 1) / kWarpsPerBlock;
  COOKILLM_RETURN_IF_ERROR(check_grid_x(blocks));
  bf16_linear_kernel<<<static_cast<unsigned>(blocks), kWarpsPerBlock * 32, 0, backend.stream()>>>(
      static_cast<__nv_bfloat16*>(out.data()), static_cast<const __nv_bfloat16*>(in.data()),
      static_cast<const __nv_bfloat16*>(weight.data()), rows, inputs, outputs);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace cookillm::cuda
