#include "core/cuda_check.hpp"
#include "kernels/cuda/hyper_connection.hpp"
#include "kernels/cuda/launch.hpp"
#include "kernels/cuda/rms_norm_row.cuh"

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

__global__ void hc_pair_kernel(float* out, const float* shared, const float* streams,
                               std::int64_t hc, std::int64_t dim, std::int64_t count) {
  COOKILLM_GRID_STRIDE(i, count) {
    const std::int64_t row = i / (2 * dim); // t * hc + s
    const std::int64_t c = i % (2 * dim);
    out[i] = c < dim ? shared[row / hc * dim + c] : streams[row * dim + c - dim];
  }
}

// Index i < n * low_rank writes lo[i], the others inject[i - n * low_rank]. Each warp of the
// first range holds 32 consecutive values of lo, a q8_1 block when low_rank is a multiple of 32,
// as it is when lo_q8 is given.
__global__ void hc_low_rank_kernel(float* lo, block_q8_1* lo_q8, float* inject, const float* proj,
                                   std::int64_t width, std::int64_t low_rank, int hc,
                                   std::int64_t lo_count, std::int64_t count) {
  const float scale = 1.0f / static_cast<float>(hc);
  COOKILLM_GRID_STRIDE(i, count) {
    if (i < lo_count) {
      const std::int64_t t = i / low_rank;
      const float z = proj[t * width + i % low_rank] * scale;
      const float value = z / (1.0f + expf(-z));
      lo[i] = value;
      if (lo_q8 != nullptr) {
        ggml::quantize_q8_1_lane(value, &lo_q8[i / QK8_1], static_cast<int>(i % QK8_1));
      }
    } else {
      const std::int64_t j = i - lo_count;
      const std::int64_t t = j / hc;
      inject[j] = proj[t * width + low_rank + j % hc] * scale;
    }
  }
}

// With q8, dim is a multiple of 32 and each warp holds one q8_1 block of out.
__global__ void hc_mix_kernel(float* out, block_q8_1* q8, const float* xn, const float* gate,
                              std::int64_t hc, std::int64_t dim, std::int64_t count) {
  const float scale = 1.0f / static_cast<float>(hc);
  COOKILLM_GRID_STRIDE(i, count) {
    const std::int64_t t = i / dim;
    const std::int64_t d = i % dim;
    float sum = 0.0f;
    for (std::int64_t s = 0; s < hc; ++s) {
      const std::int64_t at = (t * hc + s) * dim + d;
      sum += xn[at] * sigmoid(gate[at]);
    }
    const float value = sum * scale;
    out[i] = value;
    if (q8 != nullptr) {
      ggml::quantize_q8_1_lane(value, &q8[i / QK8_1], static_cast<int>(i % QK8_1));
    }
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

// One block per stream row (t, s): the update of hc_combine_kernel, then the norm of the updated
// row as rms_norm_f32_kernel norms it. Each thread norms the values it updated.
__global__ void hc_combine_norm_kernel(float* res, const float* block, const float* inject,
                                       float* xn, block_q8_1* xn_q8,
                                       const float* __restrict__ weight, bool shared_weight,
                                       std::int64_t hc, std::int64_t dim, float eps) {
  const std::int64_t row = blockIdx.x;
  const std::int64_t t = row / hc;
  const std::int64_t at = row * dim;
  float* r = res + at;
  const float* b = block + t * dim;
  for (std::int64_t i = threadIdx.x; i < dim; i += blockDim.x) {
    r[i] += b[i] * (2.0f * sigmoid(inject[row]));
  }
  rms_norm_row(xn + at, xn_q8, at, r, weight + (shared_weight ? 0 : row % hc) * dim, dim, eps);
}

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

Status hc_pair(CudaBackend& backend, const TensorView& out, const TensorView& shared,
               const TensorView& streams) {
  const std::int64_t count = out.numel();
  if (count == 0) {
    return Status::ok();
  }
  hc_pair_kernel<<<blocks_for(count), kThreads, 0, backend.stream()>>>(
      static_cast<float*>(out.data()), static_cast<const float*>(shared.data()),
      static_cast<const float*>(streams.data()), streams.shape()[1], streams.shape()[2], count);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

Status hc_low_rank(CudaBackend& backend, const TensorView& lo, const TensorView& inject,
                   const TensorView& proj, int hc, const TensorView& lo_q8) {
  const std::int64_t lo_count = lo.numel();
  const std::int64_t count = lo_count + (inject.rank() != 0 ? inject.numel() : 0);
  if (count == 0) {
    return Status::ok();
  }
  hc_low_rank_kernel<<<blocks_for(count), kThreads, 0, backend.stream()>>>(
      static_cast<float*>(lo.data()),
      lo_q8.rank() != 0 ? static_cast<block_q8_1*>(lo_q8.data()) : nullptr,
      inject.rank() != 0 ? static_cast<float*>(inject.data()) : nullptr,
      static_cast<const float*>(proj.data()), proj.shape()[1], lo.shape()[1], hc, lo_count, count);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

Status hc_mix(CudaBackend& backend, const TensorView& out, const TensorView& xn,
              const TensorView& gate, const TensorView& q8) {
  const std::int64_t count = out.numel();
  if (count == 0) {
    return Status::ok();
  }
  hc_mix_kernel<<<blocks_for(count), kThreads, 0, backend.stream()>>>(
      static_cast<float*>(out.data()),
      q8.rank() != 0 ? static_cast<block_q8_1*>(q8.data()) : nullptr,
      static_cast<const float*>(xn.data()), static_cast<const float*>(gate.data()), xn.shape()[1],
      xn.shape()[2], count);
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

Status hc_combine_norm(CudaBackend& backend, const TensorView& res, const TensorView& block,
                       const TensorView& inject, const TensorView& xn, const TensorView& weight,
                       float eps, const TensorView& xn_q8) {
  const std::int64_t rows = res.shape()[0] * res.shape()[1];
  const std::int64_t dim = res.shape()[2];
  if (rows == 0 || dim == 0) {
    return Status::ok();
  }
  COOKILLM_RETURN_IF_ERROR(check_grid_x(rows));
  hc_combine_norm_kernel<<<static_cast<unsigned>(rows), rms_norm_threads(dim), 0,
                           backend.stream()>>>(
      static_cast<float*>(res.data()), static_cast<const float*>(block.data()),
      static_cast<const float*>(inject.data()), static_cast<float*>(xn.data()),
      xn_q8.rank() != 0 ? static_cast<block_q8_1*>(xn_q8.data()) : nullptr,
      static_cast<const float*>(weight.data()), weight.shape()[0] == 1, res.shape()[1], dim, eps);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace cookillm::cuda
