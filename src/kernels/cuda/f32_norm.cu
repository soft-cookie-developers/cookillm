#include "core/cuda_check.hpp"
#include "kernels/cuda/block_reduce.cuh"
#include "kernels/cuda/f32_norm.hpp"
#include "kernels/cuda/ggml/quantize_q8_1.cuh"
#include "kernels/cuda/launch.hpp"

#include <cstdint>

namespace cookillm::cuda {
namespace {

__device__ inline float inverse_rms(const float* row, std::int64_t dim, float eps) {
  float sum = 0.0f;
  for (std::int64_t i = threadIdx.x; i < dim; i += blockDim.x) {
    sum += row[i] * row[i];
  }
  return rsqrtf(block_sum(sum) / static_cast<float>(dim) + eps);
}

// One block per row. Each thread writes only the values it read, so out may alias in. With q8, the
// warp that writes a block of 32 values also quantizes it: dim is then a multiple of 32, so each
// warp's lanes hold the values of one block in order.
__global__ void rms_norm_f32_kernel(float* out, block_q8_1* q8, const float* in,
                                    std::int64_t token_stride, std::int64_t row_stride,
                                    const float* __restrict__ weight, bool shared_weight,
                                    std::int64_t groups, std::int64_t dim, float eps) {
  const std::int64_t t = blockIdx.x / groups;
  const std::int64_t g = blockIdx.x % groups;
  const float* row = in + t * token_stride + g * row_stride;
  const float* w = weight + (shared_weight ? 0 : g) * dim;
  float* dst = out + static_cast<std::int64_t>(blockIdx.x) * dim;
  const float inv = inverse_rms(row, dim, eps);
  for (std::int64_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float value = row[i] * inv * w[i];
    dst[i] = value;
    if (q8 != nullptr) {
      const std::int64_t at = static_cast<std::int64_t>(blockIdx.x) * dim + i;
      ggml::quantize_q8_1_lane(value, &q8[at / QK8_1], static_cast<int>(at % QK8_1));
    }
  }
}

__global__ void rms_norm_sigmoid_gated_f32_kernel(float* out, const float* in, const float* gate,
                                                  std::int64_t gate_token_stride,
                                                  std::int64_t gate_row_stride,
                                                  const float* __restrict__ weight,
                                                  std::int64_t groups, std::int64_t dim,
                                                  float eps) {
  const std::int64_t t = blockIdx.x / groups;
  const std::int64_t g = blockIdx.x % groups;
  const float* row = in + static_cast<std::int64_t>(blockIdx.x) * dim;
  const float* z = gate + t * gate_token_stride + g * gate_row_stride;
  float* dst = out + static_cast<std::int64_t>(blockIdx.x) * dim;
  const float inv = inverse_rms(row, dim, eps);
  for (std::int64_t i = threadIdx.x; i < dim; i += blockDim.x) {
    dst[i] = row[i] * inv * weight[i] * (1.0f / (1.0f + expf(-z[i])));
  }
}

unsigned threads_for(std::int64_t dim) {
  const std::int64_t threads = (dim + 31) / 32 * 32;
  return static_cast<unsigned>(threads < 1024 ? threads : 1024);
}

} // namespace

Status rms_norm_f32(CudaBackend& backend, const TensorView& out, const TensorView& in,
                    const TensorView& weight, float eps, const TensorView& q8) {
  const std::int64_t rows = in.shape()[0] * in.shape()[1];
  const std::int64_t dim = in.shape()[2];
  if (rows == 0 || dim == 0) {
    return Status::ok();
  }
  COOKILLM_RETURN_IF_ERROR(check_grid_x(rows));
  rms_norm_f32_kernel<<<static_cast<unsigned>(rows), threads_for(dim), 0, backend.stream()>>>(
      static_cast<float*>(out.data()),
      q8.rank() != 0 ? static_cast<block_q8_1*>(q8.data()) : nullptr,
      static_cast<const float*>(in.data()), in.strides()[0], in.strides()[1],
      static_cast<const float*>(weight.data()), weight.shape()[0] == 1, in.shape()[1], dim, eps);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

Status rms_norm_sigmoid_gated_f32(CudaBackend& backend, const TensorView& out, const TensorView& in,
                                  const TensorView& gate, const TensorView& weight, float eps) {
  const std::int64_t rows = in.shape()[0] * in.shape()[1];
  const std::int64_t dim = in.shape()[2];
  if (rows == 0 || dim == 0) {
    return Status::ok();
  }
  COOKILLM_RETURN_IF_ERROR(check_grid_x(rows));
  rms_norm_sigmoid_gated_f32_kernel<<<static_cast<unsigned>(rows), threads_for(dim), 0,
                                      backend.stream()>>>(
      static_cast<float*>(out.data()), static_cast<const float*>(in.data()),
      static_cast<const float*>(gate.data()), gate.strides()[0], gate.strides()[1],
      static_cast<const float*>(weight.data()), in.shape()[1], dim, eps);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace cookillm::cuda
