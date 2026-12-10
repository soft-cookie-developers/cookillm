#include "core/cuda_check.hpp"
#include "kernels/cuda/block_reduce.cuh"
#include "kernels/cuda/launch.hpp"
#include "kernels/cuda/norm.hpp"

#include <cstdint>
#include <string>

#include <cuda_bf16.h>

namespace cookillm::cuda {
namespace {

// 1 / sqrt(mean(x^2) + eps) of one row, from every thread of the block. sqrtf and the division are
// correctly rounded without fast-math flags, which keeps this as close to torch.rsqrt as rsqrtf
// would not.
__device__ inline float inverse_rms(const __nv_bfloat16* row, std::int64_t dim, float eps) {
  float sum = 0.0f;
  for (std::int64_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = __bfloat162float(row[i]);
    sum += v * v;
  }
  sum = block_sum(sum);
  return 1.0f / sqrtf(sum / static_cast<float>(dim) + eps);
}

// One block per row.
__global__ void rms_norm_kernel(__nv_bfloat16* __restrict__ out,
                                const __nv_bfloat16* __restrict__ in, std::int64_t in_stride,
                                const __nv_bfloat16* __restrict__ weight, std::int64_t dim,
                                float eps) {
  const __nv_bfloat16* row = in + static_cast<std::int64_t>(blockIdx.x) * in_stride;
  __nv_bfloat16* row_out = out + static_cast<std::int64_t>(blockIdx.x) * dim;
  const float inv = inverse_rms(row, dim, eps);
  for (std::int64_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float scaled = __fmul_rn(__bfloat162float(row[i]), inv);
    row_out[i] = __float2bfloat16_rn(__fmul_rn(scaled, 1.0f + __bfloat162float(weight[i])));
  }
}

// One block per row. The row's float32 sums stay in shared memory: the residual is overwritten with
// their rounding before the norm, which needs them unrounded.
__global__ void add_rms_norm_kernel(__nv_bfloat16* out, __nv_bfloat16* __restrict__ residual,
                                    const __nv_bfloat16* in, std::int64_t in_stride,
                                    const __nv_bfloat16* __restrict__ weight, std::int64_t dim,
                                    float eps) {
  extern __shared__ float sums[];
  const __nv_bfloat16* row = in + static_cast<std::int64_t>(blockIdx.x) * in_stride;
  __nv_bfloat16* res_row = residual + static_cast<std::int64_t>(blockIdx.x) * dim;
  __nv_bfloat16* row_out = out + static_cast<std::int64_t>(blockIdx.x) * dim;
  float squares = 0.0f;
  for (std::int64_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float s = __fadd_rn(__bfloat162float(row[i]), __bfloat162float(res_row[i]));
    sums[i] = s;
    res_row[i] = __float2bfloat16_rn(s);
    squares += s * s;
  }
  // Each thread reads back only the sums it wrote, so the barrier inside block_sum is enough.
  const float inv = 1.0f / sqrtf(block_sum(squares) / static_cast<float>(dim) + eps);
  for (std::int64_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float scaled = __fmul_rn(sums[i], inv);
    row_out[i] = __float2bfloat16_rn(__fmul_rn(scaled, 1.0f + __bfloat162float(weight[i])));
  }
}

__global__ void rms_norm_gated_kernel(__nv_bfloat16* __restrict__ out,
                                      const __nv_bfloat16* __restrict__ in, std::int64_t in_stride,
                                      const __nv_bfloat16* __restrict__ gate,
                                      std::int64_t gate_stride,
                                      const __nv_bfloat16* __restrict__ weight, std::int64_t dim,
                                      float eps) {
  const __nv_bfloat16* row = in + static_cast<std::int64_t>(blockIdx.x) * in_stride;
  const __nv_bfloat16* gate_row = gate + static_cast<std::int64_t>(blockIdx.x) * gate_stride;
  __nv_bfloat16* row_out = out + static_cast<std::int64_t>(blockIdx.x) * dim;
  const float inv = inverse_rms(row, dim, eps);
  for (std::int64_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float weighted =
        __fmul_rn(__fmul_rn(__bfloat162float(row[i]), inv), __bfloat162float(weight[i]));
    const float z = __bfloat162float(gate_row[i]);
    const float silu = __fmul_rn(z, __fdiv_rn(1.0f, 1.0f + expf(-z)));
    row_out[i] = __float2bfloat16_rn(__fmul_rn(weighted, silu));
  }
}

// Threads per row: enough to cover the row once in steps of 32, up to 1024.
unsigned threads_for(std::int64_t dim) {
  std::int64_t threads = (dim + 31) / 32 * 32;
  return static_cast<unsigned>(threads < 1024 ? threads : 1024);
}

} // namespace

Status rms_norm(CudaBackend& backend, const TensorView& out, const TensorView& in,
                const TensorView& weight, float eps) {
  const std::int64_t rows = in.shape()[0];
  const std::int64_t dim = in.shape()[1];
  if (rows == 0) {
    return Status::ok();
  }
  COOKILLM_RETURN_IF_ERROR(check_grid_x(rows));
  rms_norm_kernel<<<static_cast<unsigned>(rows), threads_for(dim), 0, backend.stream()>>>(
      static_cast<__nv_bfloat16*>(out.data()), static_cast<const __nv_bfloat16*>(in.data()),
      in.strides()[0], static_cast<const __nv_bfloat16*>(weight.data()), dim, eps);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

Status add_rms_norm(CudaBackend& backend, const TensorView& out, const TensorView& residual,
                    const TensorView& in, const TensorView& weight, float eps) {
  const std::int64_t rows = in.shape()[0];
  const std::int64_t dim = in.shape()[1];
  if (rows == 0) {
    return Status::ok();
  }
  constexpr std::int64_t kMaxSharedBytes = 48 * 1024;
  const std::int64_t shared = dim * static_cast<std::int64_t>(sizeof(float));
  if (shared > kMaxSharedBytes) {
    return Status(StatusCode::kInvalidArgument,
                  "add_rms_norm: rows of " + std::to_string(dim) + " do not fit in shared memory");
  }
  COOKILLM_RETURN_IF_ERROR(check_grid_x(rows));
  add_rms_norm_kernel<<<static_cast<unsigned>(rows), threads_for(dim),
                        static_cast<std::size_t>(shared), backend.stream()>>>(
      static_cast<__nv_bfloat16*>(out.data()), static_cast<__nv_bfloat16*>(residual.data()),
      static_cast<const __nv_bfloat16*>(in.data()), in.strides()[0],
      static_cast<const __nv_bfloat16*>(weight.data()), dim, eps);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

Status rms_norm_gated(CudaBackend& backend, const TensorView& out, const TensorView& in,
                      const TensorView& gate, const TensorView& weight, float eps) {
  const std::int64_t rows = in.shape()[0];
  const std::int64_t dim = in.shape()[1];
  if (rows == 0) {
    return Status::ok();
  }
  COOKILLM_RETURN_IF_ERROR(check_grid_x(rows));
  rms_norm_gated_kernel<<<static_cast<unsigned>(rows), threads_for(dim), 0, backend.stream()>>>(
      static_cast<__nv_bfloat16*>(out.data()), static_cast<const __nv_bfloat16*>(in.data()),
      in.strides()[0], static_cast<const __nv_bfloat16*>(gate.data()), gate.strides()[0],
      static_cast<const __nv_bfloat16*>(weight.data()), dim, eps);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace cookillm::cuda
