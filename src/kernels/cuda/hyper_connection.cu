#include "core/cuda_check.hpp"
#include "kernels/cuda/hyper_connection.hpp"

#include <cstdint>

namespace cookillm::cuda {
namespace {

constexpr int kThreads = 256;

unsigned blocks_for(std::int64_t count) {
  const std::int64_t wanted = (count + kThreads - 1) / kThreads;
  return static_cast<unsigned>(wanted < 65535 ? wanted : 65535);
}

__device__ inline float sigmoid(float z) {
  return 1.0f / (1.0f + expf(-z));
}

#define COOKILLM_GRID_STRIDE(i, count)                                                             \
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;          \
       i < (count); i += static_cast<std::int64_t>(gridDim.x) * blockDim.x)

__global__ void hc_expand_kernel(float* res, const float* x, std::int64_t hc, std::int64_t dim,
                                 std::int64_t count) {
  COOKILLM_GRID_STRIDE(i, count) {
    const std::int64_t t = i / (hc * dim);
    res[i] = x[t * dim + i % dim];
  }
}

__global__ void hc_low_rank_kernel(float* lo, float* inject, const float* proj, std::int64_t width,
                                   std::int64_t low_rank, int hc, std::int64_t count) {
  const float scale = 1.0f / static_cast<float>(hc);
  COOKILLM_GRID_STRIDE(i, count) {
    const std::int64_t t = i / width;
    const std::int64_t c = i % width;
    const float z = proj[i] * scale;
    if (c < low_rank) {
      lo[t * low_rank + c] = z / (1.0f + expf(-z));
    } else {
      inject[t * hc + (c - low_rank)] = z;
    }
  }
}

__global__ void hc_mix_kernel(float* out, const float* xn, const float* gate, std::int64_t hc,
                              std::int64_t dim, std::int64_t count) {
  const float scale = 1.0f / static_cast<float>(hc);
  COOKILLM_GRID_STRIDE(i, count) {
    const std::int64_t t = i / dim;
    const std::int64_t d = i % dim;
    float sum = 0.0f;
    for (std::int64_t s = 0; s < hc; ++s) {
      const std::int64_t at = (t * hc + s) * dim + d;
      sum += xn[at] * sigmoid(gate[at]);
    }
    out[i] = sum * scale;
  }
}

__global__ void hc_combine_kernel(float* res, const float* block, const float* inject,
                                  std::int64_t hc, std::int64_t dim, std::int64_t count) {
  COOKILLM_GRID_STRIDE(i, count) {
    const std::int64_t row = i / dim;
    const std::int64_t t = row / hc;
    res[i] += block[t * dim + i % dim] * (2.0f * sigmoid(inject[row]));
  }
}

#undef COOKILLM_GRID_STRIDE

} // namespace

Status hc_expand(CudaBackend& backend, const TensorView& res, const TensorView& x) {
  const std::int64_t count = res.numel();
  if (count == 0) {
    return Status::ok();
  }
  hc_expand_kernel<<<blocks_for(count), kThreads, 0, backend.stream()>>>(
      static_cast<float*>(res.data()), static_cast<const float*>(x.data()), res.shape()[1],
      res.shape()[2], count);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

Status hc_low_rank(CudaBackend& backend, const TensorView& lo, const TensorView& inject,
                   const TensorView& proj, int hc) {
  const std::int64_t count = proj.numel();
  if (count == 0) {
    return Status::ok();
  }
  hc_low_rank_kernel<<<blocks_for(count), kThreads, 0, backend.stream()>>>(
      static_cast<float*>(lo.data()),
      inject.rank() != 0 ? static_cast<float*>(inject.data()) : nullptr,
      static_cast<const float*>(proj.data()), proj.shape()[1], lo.shape()[1], hc, count);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

Status hc_mix(CudaBackend& backend, const TensorView& out, const TensorView& xn,
              const TensorView& gate) {
  const std::int64_t count = out.numel();
  if (count == 0) {
    return Status::ok();
  }
  hc_mix_kernel<<<blocks_for(count), kThreads, 0, backend.stream()>>>(
      static_cast<float*>(out.data()), static_cast<const float*>(xn.data()),
      static_cast<const float*>(gate.data()), xn.shape()[1], xn.shape()[2], count);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

Status hc_combine(CudaBackend& backend, const TensorView& res, const TensorView& block,
                  const TensorView& inject) {
  const std::int64_t count = res.numel();
  if (count == 0) {
    return Status::ok();
  }
  hc_combine_kernel<<<blocks_for(count), kThreads, 0, backend.stream()>>>(
      static_cast<float*>(res.data()), static_cast<const float*>(block.data()),
      static_cast<const float*>(inject.data()), res.shape()[1], res.shape()[2], count);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace cookillm::cuda
