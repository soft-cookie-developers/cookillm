#include "core/cuda_check.hpp"
#include "kernels/cuda/f32_activation.hpp"

#include <cstdint>

namespace cookillm::cuda {
namespace {

constexpr int kThreads = 256;

unsigned blocks_for(std::int64_t count) {
  const std::int64_t wanted = (count + kThreads - 1) / kThreads;
  return static_cast<unsigned>(wanted < 65535 ? wanted : 65535);
}

// Each element is read before the same thread writes it, so out may alias an input.
__global__ void swiglu_f32_kernel(float* out, const float* gate, const float* up,
                                  std::int64_t count) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += stride) {
    const float z = gate[i];
    out[i] = z / (1.0f + expf(-z)) * up[i];
  }
}

__global__ void sigmoid_mul_f32_kernel(float* out, const float* x, const float* gate,
                                       std::int64_t gate_token_stride, std::int64_t gate_row_stride,
                                       std::int64_t groups, std::int64_t dim, std::int64_t count) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += stride) {
    const std::int64_t row = i / dim;
    const float z =
        gate[(row / groups) * gate_token_stride + (row % groups) * gate_row_stride + i % dim];
    out[i] = x[i] * (1.0f / (1.0f + expf(-z)));
  }
}

} // namespace

Status swiglu_f32(CudaBackend& backend, const TensorView& out, const TensorView& gate,
                  const TensorView& up) {
  const std::int64_t count = out.numel();
  if (count == 0) {
    return Status::ok();
  }
  swiglu_f32_kernel<<<blocks_for(count), kThreads, 0, backend.stream()>>>(
      static_cast<float*>(out.data()), static_cast<const float*>(gate.data()),
      static_cast<const float*>(up.data()), count);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

Status sigmoid_mul_f32(CudaBackend& backend, const TensorView& out, const TensorView& x,
                       const TensorView& gate) {
  const std::int64_t count = out.numel();
  if (count == 0) {
    return Status::ok();
  }
  sigmoid_mul_f32_kernel<<<blocks_for(count), kThreads, 0, backend.stream()>>>(
      static_cast<float*>(out.data()), static_cast<const float*>(x.data()),
      static_cast<const float*>(gate.data()), gate.strides()[0], gate.strides()[1], out.shape()[1],
      out.shape()[2], count);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace cookillm::cuda
