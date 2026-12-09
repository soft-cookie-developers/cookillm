#include "core/cuda_check.hpp"
#include "kernels/cuda/block_reduce.cuh"
#include "kernels/cuda/launch.hpp"
#include "kernels/cuda/ngram_embedding.hpp"

#include <cstdint>

namespace cookillm::cuda {
namespace {

// One block per (token, stream).
__global__ void ngram_gate_kernel(float* gated, const float* key, const float* query,
                                  const float* value, std::int64_t hc, std::int64_t dim) {
  const std::int64_t row = blockIdx.x;
  const std::int64_t t = row / hc;
  const float* k = key + row * dim;
  const float* q = query + row * dim;
  float s = 0.0f;
  for (std::int64_t i = threadIdx.x; i < dim; i += blockDim.x) {
    s += k[i] * q[i];
  }
  s = block_sum(s) * (1.0f / sqrtf(static_cast<float>(dim)));
  const float sign = s > 0.0f ? 1.0f : (s < 0.0f ? -1.0f : 0.0f);
  const float gate = 1.0f / (1.0f + expf(-(sign * sqrtf(fmaxf(fabsf(s), 1e-6f)))));
  for (std::int64_t i = threadIdx.x; i < dim; i += blockDim.x) {
    gated[row * dim + i] = value[t * dim + i] * gate;
  }
}

// One thread per channel, taking the step's rows in order, so that rows of one slot see each
// other's inputs.
__global__ void ngram_conv_add_kernel(float* streams, const float* gated, const float* in,
                                      float* state, std::int64_t slot_count, const float* weight,
                                      const std::int32_t* slots, std::int64_t channels, int width,
                                      int dilation, std::int64_t n) {
  const int history = (width - 1) * dilation;
  for (std::int64_t c = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       c < channels; c += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const float* w = weight + c * width;
    for (std::int64_t t = 0; t < n; ++t) {
      const std::int32_t slot = slots[t];
      if (slot < 0 || slot >= slot_count) {
        continue;
      }
      const std::int64_t i = t * channels + c;
      float* h = state + (slot * channels + c) * history;
      const float xc = in[i];
      float sum = 0.0f;
      for (int j = 0; j + 1 < width; ++j) {
        sum += w[j] * h[j * dilation];
      }
      sum += w[width - 1] * xc;
      streams[i] += gated[i] + sum / (1.0f + expf(-sum));
      for (int j = 0; j + 1 < history; ++j) {
        h[j] = h[j + 1];
      }
      h[history - 1] = xc;
    }
  }
}

} // namespace

Status ngram_gate(CudaBackend& backend, const TensorView& gated, const TensorView& key,
                  const TensorView& query, const TensorView& value) {
  const std::int64_t rows = key.shape()[0] * key.shape()[1];
  if (rows == 0) {
    return Status::ok();
  }
  COOKILLM_RETURN_IF_ERROR(check_grid_x(rows));
  ngram_gate_kernel<<<static_cast<unsigned>(rows), 256, 0, backend.stream()>>>(
      static_cast<float*>(gated.data()), static_cast<const float*>(key.data()),
      static_cast<const float*>(query.data()), static_cast<const float*>(value.data()),
      key.shape()[1], key.shape()[2]);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

Status ngram_conv_add(CudaBackend& backend, const TensorView& streams, const TensorView& gated,
                      const TensorView& in, const TensorView& state, const TensorView& weight,
                      std::int64_t dilation, const TensorView& slots) {
  const std::int64_t n = streams.shape()[0];
  const std::int64_t channels = streams.shape()[1];
  if (n == 0 || channels == 0) {
    return Status::ok();
  }
  constexpr int kThreads = 256;
  const std::int64_t wanted = (channels + kThreads - 1) / kThreads;
  ngram_conv_add_kernel<<<static_cast<unsigned>(wanted < 65535 ? wanted : 65535), kThreads, 0,
                          backend.stream()>>>(
      static_cast<float*>(streams.data()), static_cast<const float*>(gated.data()),
      static_cast<const float*>(in.data()), static_cast<float*>(state.data()), state.shape()[0],
      static_cast<const float*>(weight.data()), static_cast<const std::int32_t*>(slots.data()),
      channels, static_cast<int>(weight.shape()[1]), static_cast<int>(dilation), n);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace cookillm::cuda
