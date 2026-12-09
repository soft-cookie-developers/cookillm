#include "core/cuda_check.hpp"
#include "kernels/cuda/f32_norm_rope.hpp"
#include "kernels/cuda/launch.hpp"
#include "kernels/cuda/rms_norm_row.cuh"
#include "kernels/cuda/rope_neox.cuh"

#include <cstdint>

namespace cookillm::cuda {
namespace {

// One block per head, as rms_norm_f32_kernel takes them: the normed head goes to shared memory,
// then each rotated pair, and each value past the rotation, to out.
__global__ void rms_norm_rope_f32_kernel(float* out, const float* in, std::int64_t token_stride,
                                         std::int64_t head_stride, const float* __restrict__ weight,
                                         bool shared_weight, const std::int32_t* positions,
                                         std::int64_t heads, std::int64_t dim, int half_rotary,
                                         float theta_scale, float eps) {
  extern __shared__ float normed[];
  const std::int64_t t = blockIdx.x / heads;
  const std::int64_t h = blockIdx.x % heads;
  rms_norm_row(normed, nullptr, 0, in + t * token_stride + h * head_stride,
               weight + (shared_weight ? 0 : h) * dim, dim, eps);
  __syncthreads();
  float* dst = out + static_cast<std::int64_t>(blockIdx.x) * dim;
  const auto position = static_cast<float>(positions[t]);
  for (std::int64_t i = threadIdx.x; i < dim; i += blockDim.x) {
    if (i < half_rotary) {
      float x0 = normed[i];
      float x1 = normed[i + half_rotary];
      rope_neox_pair(x0, x1, position, static_cast<int>(i), theta_scale);
      dst[i] = x0;
      dst[i + half_rotary] = x1;
    } else if (i >= 2 * half_rotary) {
      dst[i] = normed[i];
    }
  }
}

} // namespace

Status rms_norm_rope_f32(CudaBackend& backend, const TensorView& out, const TensorView& in,
                         const TensorView& weight, float eps, const TensorView& positions,
                         std::int64_t rotary_dim, float base) {
  const std::int64_t rows = in.shape()[0] * in.shape()[1];
  const std::int64_t dim = in.shape()[2];
  if (rows == 0) {
    return Status::ok();
  }
  COOKILLM_RETURN_IF_ERROR(check_grid_x(rows));
  rms_norm_rope_f32_kernel<<<static_cast<unsigned>(rows), rms_norm_threads(dim),
                             static_cast<std::size_t>(dim) * sizeof(float), backend.stream()>>>(
      static_cast<float*>(out.data()), static_cast<const float*>(in.data()), in.strides()[0],
      in.strides()[1], static_cast<const float*>(weight.data()), weight.shape()[0] == 1,
      static_cast<const std::int32_t*>(positions.data()), in.shape()[1], dim,
      static_cast<int>(rotary_dim / 2), powf(base, -2.0f / static_cast<float>(rotary_dim)), eps);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace cookillm::cuda
