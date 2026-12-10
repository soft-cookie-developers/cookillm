#include "core/cuda_check.hpp"
#include "kernels/cuda/block_reduce.cuh"
#include "kernels/cuda/causal_conv_rows.cuh"
#include "kernels/cuda/launch.hpp"
#include "kernels/cuda/ngram_embedding.hpp"

#include <cstdint>
#include <string>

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

// Grid (channel chunks, rows), one thread per row and channel (causal_conv_rows.cuh): taps j of
// the convolution read the inputs (width - 1 - j) * dilation rows back, the last tap the row's
// own. The sum is the one a step of one row computes from the state: the taps' products, oldest
// first, then the input's.
__global__ void ngram_conv_add_kernel(float* streams, const float* gated, const float* in,
                                      const float* state, std::int64_t slot_count,
                                      const float* weight, const std::int32_t* slots,
                                      std::int64_t channels, int width, int dilation,
                                      float* after) {
  const std::int64_t t = blockIdx.y;
  const std::int64_t c = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int32_t slot = slots[t];
  if (c >= channels || slot < 0 || slot >= slot_count) {
    return;
  }
  const int history = (width - 1) * dilation;
  const int before = run_before(slots, t, history);
  const float* h = state + (slot * channels + c) * history;
  const float* w = weight + c * width;
  const std::int64_t i = t * channels + c;
  float sum = 0.0f;
  for (int j = 0; j + 1 < width; ++j) {
    sum += w[j] * conv_input(in, channels, h, t, c, history - j * dilation, before, history);
  }
  sum += w[width - 1] * in[i];
  streams[i] += gated[i] + sum / (1.0f + expf(-sum));
  if (after != nullptr) {
    conv_window_after(in, channels, h, t, c, before, history, after + i * history);
  }
}

// Grid (channel chunks, rows): the slot's state moves on past the step (advance_conv_state).
__global__ void ngram_state_kernel(const float* in, float* state, std::int64_t slot_count,
                                   const std::int32_t* slots, std::int64_t channels, int history,
                                   std::int64_t n) {
  const std::int64_t t = blockIdx.y;
  const std::int64_t c = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c < channels) {
    advance_conv_state(in, channels, state, slot_count, slots, channels, history, t, c, n);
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
                      std::int64_t dilation, const TensorView& slots, const TensorView& after) {
  const std::int64_t n = streams.shape()[0];
  const std::int64_t channels = streams.shape()[1];
  if (n == 0 || channels == 0) {
    return Status::ok();
  }
  const int width = static_cast<int>(weight.shape()[1]);
  const std::int64_t history = (width - 1) * dilation;
  if (n > 65535 || history < 0 || history > kMaxConvHistory) {
    return Status(StatusCode::kInvalidArgument,
                  "ngram_conv_add: " + std::to_string(n) + " rows and a history of " +
                      std::to_string(history) + "; at most 65535 and " +
                      std::to_string(kMaxConvHistory));
  }
  constexpr int kThreads = 256;
  const dim3 grid(static_cast<unsigned>((channels + kThreads - 1) / kThreads),
                  static_cast<unsigned>(n));
  ngram_conv_add_kernel<<<grid, kThreads, 0, backend.stream()>>>(
      static_cast<float*>(streams.data()), static_cast<const float*>(gated.data()),
      static_cast<const float*>(in.data()), static_cast<const float*>(state.data()),
      state.shape()[0], static_cast<const float*>(weight.data()),
      static_cast<const std::int32_t*>(slots.data()), channels, width, static_cast<int>(dilation),
      after.rank() != 0 ? static_cast<float*>(after.data()) : nullptr);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  ngram_state_kernel<<<grid, kThreads, 0, backend.stream()>>>(
      static_cast<const float*>(in.data()), static_cast<float*>(state.data()), state.shape()[0],
      static_cast<const std::int32_t*>(slots.data()), channels, static_cast<int>(history), n);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace cookillm::cuda
