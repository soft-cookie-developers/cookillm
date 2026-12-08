#include "core/cuda_check.hpp"
#include "kernels/cuda/block_reduce.cuh"
#include "kernels/cuda/launch.hpp"
#include "kernels/cuda/moe_routing.hpp"
#include "kernels/moe_routing.hpp"

#include <cstdint>

namespace cookillm::cuda {
namespace {

// The larger of two (probability, expert) pairs; the lower expert wins a tie.
__device__ inline void keep_best(float& p, int& e, float other_p, int other_e) {
  if (other_p > p || (other_p == p && other_e < e)) {
    p = other_p;
    e = other_e;
  }
}

// The best pair over the block, returned to every thread. blockDim.x is a multiple of 32.
__device__ inline void block_best(float& p, int& e) {
  __shared__ float warp_p[32];
  __shared__ int warp_e[32];
  for (int offset = 16; offset > 0; offset /= 2) {
    keep_best(p, e, __shfl_xor_sync(0xffffffffu, p, offset),
              __shfl_xor_sync(0xffffffffu, e, offset));
  }
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  if (lane == 0) {
    warp_p[warp] = p;
    warp_e[warp] = e;
  }
  __syncthreads();
  const int warps = blockDim.x / 32;
  p = lane < warps ? warp_p[lane] : -1.0f;
  e = lane < warps ? warp_e[lane] : 0x7fffffff;
  for (int offset = 16; offset > 0; offset /= 2) {
    keep_best(p, e, __shfl_xor_sync(0xffffffffu, p, offset),
              __shfl_xor_sync(0xffffffffu, e, offset));
  }
  __syncthreads();
}

__device__ inline float block_max(float value) {
  __shared__ float warp_max[32];
  for (int offset = 16; offset > 0; offset /= 2) {
    value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
  }
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  if (lane == 0) {
    warp_max[warp] = value;
  }
  __syncthreads();
  const int warps = blockDim.x / 32;
  value = lane < warps ? warp_max[lane] : -INFINITY;
  for (int offset = 16; offset > 0; offset /= 2) {
    value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
  }
  __syncthreads();
  return value;
}

// One block per token, one thread per expert.
__global__ void moe_route_kernel(std::int32_t* ids, float* weights, const float* logits,
                                 int experts, int k) {
  const float* row = logits + static_cast<std::int64_t>(blockIdx.x) * experts;
  const int e = threadIdx.x;
  const bool live = e < experts;
  const float x = live ? row[e] : -INFINITY;
  const float max = block_max(x);
  const float ex = live ? expf(x - max) : 0.0f;
  const float p = ex / block_sum(ex);
  bool taken = !live;
  float chosen_sum = 0.0f;
  __shared__ float chosen_p[kMoeMaxExperts];
  for (int j = 0; j < k; ++j) {
    float best_p = taken ? -1.0f : p;
    int best_e = taken ? 0x7fffffff : e;
    block_best(best_p, best_e);
    if (e == best_e) {
      taken = true;
    }
    if (threadIdx.x == 0) {
      ids[blockIdx.x * k + j] = best_e;
      chosen_p[j] = best_p;
    }
    chosen_sum += best_p;
  }
  __syncthreads();
  if (threadIdx.x < static_cast<unsigned>(k)) {
    weights[blockIdx.x * k + threadIdx.x] =
        chosen_p[threadIdx.x] / fmaxf(chosen_sum, 6.103515625e-5f);
  }
}

__global__ void moe_combine_kernel(float* out, const float* experts, const float* weights,
                                   const float* shared, const float* shared_logit, std::int64_t k,
                                   std::int64_t dim, std::int64_t count) {
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const std::int64_t t = i / dim;
    const std::int64_t d = i % dim;
    float sum = 0.0f;
    for (std::int64_t j = 0; j < k; ++j) {
      sum += experts[(t * k + j) * dim + d] * weights[t * k + j];
    }
    out[i] = sum + shared[i] * (1.0f / (1.0f + expf(-shared_logit[t])));
  }
}

} // namespace

Status moe_route(CudaBackend& backend, const TensorView& ids, const TensorView& weights,
                 const TensorView& logits) {
  const std::int64_t n = logits.shape()[0];
  if (n == 0) {
    return Status::ok();
  }
  COOKILLM_RETURN_IF_ERROR(check_grid_x(n));
  const auto experts = static_cast<int>(logits.shape()[1]);
  const unsigned threads = static_cast<unsigned>((experts + 31) / 32 * 32);
  moe_route_kernel<<<static_cast<unsigned>(n), threads, 0, backend.stream()>>>(
      static_cast<std::int32_t*>(ids.data()), static_cast<float*>(weights.data()),
      static_cast<const float*>(logits.data()), experts, static_cast<int>(ids.shape()[1]));
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

Status moe_combine(CudaBackend& backend, const TensorView& out, const TensorView& experts,
                   const TensorView& weights, const TensorView& shared,
                   const TensorView& shared_logit) {
  const std::int64_t count = out.numel();
  if (count == 0) {
    return Status::ok();
  }
  constexpr int kThreads = 256;
  const std::int64_t wanted = (count + kThreads - 1) / kThreads;
  moe_combine_kernel<<<static_cast<unsigned>(wanted < 65535 ? wanted : 65535), kThreads, 0,
                       backend.stream()>>>(
      static_cast<float*>(out.data()), static_cast<const float*>(experts.data()),
      static_cast<const float*>(weights.data()), static_cast<const float*>(shared.data()),
      static_cast<const float*>(shared_logit.data()), experts.shape()[1], experts.shape()[2],
      count);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace cookillm::cuda
