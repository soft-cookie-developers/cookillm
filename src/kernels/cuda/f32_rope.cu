#include "core/cuda_check.hpp"
#include "kernels/cuda/f32_rope.hpp"

#include <cstdint>

namespace cookillm::cuda {
namespace {

// One thread per rotated pair.
__global__ void rope_neox_f32_kernel(float* x, const std::int32_t* positions, std::int64_t heads,
                                     std::int64_t dim, std::int64_t half, float theta_scale,
                                     std::int64_t count) {
  for (std::int64_t p = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; p < count;
       p += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const std::int64_t i = p % half;
    const std::int64_t row = p / half;
    const std::int64_t t = row / heads;
    float* head = x + row * dim;
    const float theta = static_cast<float>(positions[t]) * powf(theta_scale, static_cast<float>(i));
    const float c = cosf(theta);
    const float s = sinf(theta);
    const float x0 = head[i];
    const float x1 = head[i + half];
    head[i] = x0 * c - x1 * s;
    head[i + half] = x0 * s + x1 * c;
  }
}

} // namespace

Status rope_neox_f32(CudaBackend& backend, const TensorView& x, const TensorView& positions,
                     std::int64_t rotary_dim, float base) {
  const std::int64_t half = rotary_dim / 2;
  const std::int64_t count = x.shape()[0] * x.shape()[1] * half;
  if (count == 0) {
    return Status::ok();
  }
  constexpr int kThreads = 256;
  const std::int64_t wanted = (count + kThreads - 1) / kThreads;
  rope_neox_f32_kernel<<<static_cast<unsigned>(wanted < 65535 ? wanted : 65535), kThreads, 0,
                         backend.stream()>>>(
      static_cast<float*>(x.data()), static_cast<const std::int32_t*>(positions.data()),
      x.shape()[1], x.shape()[2], half, powf(base, -2.0f / static_cast<float>(rotary_dim)), count);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace cookillm::cuda
