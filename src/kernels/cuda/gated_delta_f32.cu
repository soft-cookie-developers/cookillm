#include "core/cuda_check.hpp"
#include "kernels/cuda/causal_conv_rows.cuh"
#include "kernels/cuda/gated_delta_f32.hpp"
#include "kernels/cuda/launch.hpp"
#include "kernels/gated_delta_f32.hpp"

#include <cstdint>
#include <string>

namespace cookillm::cuda {
namespace {

constexpr int kWarps = 4;
// State rows (value indices) per block: each warp takes every kWarps-th of them.
constexpr int kRowsPerBlock = 16;
static_assert(kRowsPerBlock % kWarps == 0);
constexpr int kMaxPerLane = static_cast<int>(kMaxDeltaHeadDim / 32);

__device__ inline float warp_sum(float value) {
  for (int offset = 16; offset > 0; offset /= 2) {
    value += __shfl_xor_sync(0xffffffffu, value, offset);
  }
  return value;
}

// Grid (channel chunks, rows), one thread per row and channel. Each output reads the inputs of
// its run's earlier rows from the step and the rest from the state as the step found it, so rows
// are independent; conv_state_kernel then moves the state on. The sum is the one a step of one
// row computes from the state: the products of the history, oldest first, then the input's.
__global__ void conv1d_silu_f32_kernel(float* out, const float* in, std::int64_t in_stride,
                                       const float* state, std::int64_t slot_count,
                                       const float* weight, const std::int32_t* slots,
                                       std::int64_t channels, int width, float* saved) {
  const std::int64_t t = blockIdx.y;
  const std::int64_t c = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  const std::int32_t slot = slots[t];
  if (slot < 0 || slot >= slot_count) {
    out[t * channels + c] = __int_as_float(0x7fc00000);
    return;
  }
  const int history = width - 1;
  const int before = run_before(slots, t, history);
  const float* h = state + (slot * channels + c) * history;
  const float* w = weight + c * width;
  float sum = 0.0f;
  for (int j = 0; j < history; ++j) {
    sum += w[j] * conv_input(in, in_stride, h, t, c, history - j, before, history);
  }
  const float xc = in[t * in_stride + c];
  sum += w[history] * xc;
  out[t * channels + c] = sum / (1.0f + expf(-sum));
  if (saved != nullptr) {
    conv_window_after(in, in_stride, h, t, c, before, history,
                      saved + (t * channels + c) * history);
  }
}

// Grid (channel chunks, rows): the thread of a run's last row and a channel moves the slot's
// state on (advance_conv_state).
__global__ void conv_state_kernel(const float* in, std::int64_t in_stride, float* state,
                                  std::int64_t slot_count, const std::int32_t* slots,
                                  std::int64_t channels, int width, std::int64_t n) {
  const std::int64_t t = blockIdx.y;
  const std::int64_t c = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c < channels) {
    advance_conv_state(in, in_stride, state, slot_count, slots, channels, width - 1, t, c, n);
  }
}

// Grid (row chunks, value heads). Each warp takes the step's rows in order, so that rows of one
// slot see each other's state: for each it normalizes q and k itself, holding the key values
// i = lane + 32 m, then updates whole state rows, which are independent. A warp's state rows
// stay in registers while consecutive rows name the same slot, and go back to memory when the
// slot changes or the step ends; each update is the one a step of that row alone computes from
// the state in memory, so the results are the same bit for bit. PerLane, the key values a lane
// holds, is a template argument so that the loops unroll and the rows stay in registers.
template <int PerLane>
__global__ void gated_delta_step_f32_kernel(float* out, const float* conv, std::int64_t width,
                                            const float* beta_alpha, const float* dt_bias,
                                            const float* a, float* state, std::int64_t slot_count,
                                            const std::int32_t* slots, int n, int key_heads,
                                            int value_heads, int dim, float eps, float* saved) {
  constexpr int kRowsPerWarp = kRowsPerBlock / kWarps;
  const int h = blockIdx.y;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int row_start = blockIdx.x * kRowsPerBlock;
  constexpr int per_lane = PerLane;
  const int kh = h % key_heads;
  const float scale = rsqrtf(static_cast<float>(dim));

  // values[r] holds the warp's state row row_start + warp + kWarps r of slot `held`.
  float values[kRowsPerWarp][PerLane];
  std::int32_t held = -1;
  const auto state_row = [&](std::int32_t slot, int j) {
    return state + ((static_cast<std::int64_t>(slot) * value_heads + h) * dim + j) * dim;
  };
  const auto store = [&] {
    if (held < 0) {
      return;
    }
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      const int j = row_start + warp + kWarps * r;
      if (j >= dim) {
        break;
      }
      float* s_row = state_row(held, j);
#pragma unroll
      for (int m = 0; m < per_lane; ++m) {
        const int i = lane + 32 * m;
        if (i < dim) {
          s_row[i] = values[r][m];
        }
      }
    }
    held = -1;
  };

  for (int t = 0; t < n; ++t) {
    const std::int32_t slot = slots[t];
    float* y = out + (static_cast<std::int64_t>(t) * value_heads + h) * dim;
    if (slot < 0 || slot >= slot_count) {
      for (int j = row_start + warp; j < row_start + kRowsPerBlock && j < dim; j += kWarps) {
        if (lane == 0) {
          y[j] = __int_as_float(0x7fc00000);
        }
      }
      continue;
    }
    if (slot != held) {
      store();
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) {
        const int j = row_start + warp + kWarps * r;
        if (j >= dim) {
          break;
        }
        const float* s_row = state_row(slot, j);
#pragma unroll
        for (int m = 0; m < per_lane; ++m) {
          const int i = lane + 32 * m;
          values[r][m] = i < dim ? s_row[i] : 0.0f;
        }
      }
      held = slot;
    }
    const float* row = conv + t * width;
    const float* q_in = row + kh * dim;
    const float* k_in = row + (key_heads + kh) * dim;
    const float* v = row + 2 * key_heads * dim + h * dim;

    float q[PerLane];
    float k[PerLane];
    float q_sq = 0.0f;
    float k_sq = 0.0f;
#pragma unroll
    for (int m = 0; m < per_lane; ++m) {
      const int i = lane + 32 * m;
      q[m] = i < dim ? q_in[i] : 0.0f;
      k[m] = i < dim ? k_in[i] : 0.0f;
      q_sq += q[m] * q[m];
      k_sq += k[m] * k[m];
    }
    const float q_inv = rsqrtf(warp_sum(q_sq) + eps);
    const float k_inv = rsqrtf(warp_sum(k_sq) + eps);
#pragma unroll
    for (int m = 0; m < per_lane; ++m) {
      q[m] *= q_inv;
      k[m] *= k_inv;
    }

    const float* ba = beta_alpha + static_cast<std::int64_t>(t) * 2 * value_heads;
    const float beta = 1.0f / (1.0f + expf(-ba[h]));
    const float z = ba[value_heads + h] + dt_bias[h];
    const float softplus = z > 20.0f ? z : log1pf(expf(z));
    const float g = expf(softplus * a[h]);

#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      const int j = row_start + warp + kWarps * r;
      if (j >= dim) {
        break;
      }
      float* saved_row =
          saved != nullptr
              ? saved + ((static_cast<std::int64_t>(t) * value_heads + h) * dim + j) * dim
              : nullptr;
      float dot = 0.0f;
#pragma unroll
      for (int m = 0; m < per_lane; ++m) {
        if (lane + 32 * m < dim) {
          values[r][m] *= g;
        }
        dot += values[r][m] * k[m];
      }
      const float d = (v[j] - warp_sum(dot)) * beta;
      float out_dot = 0.0f;
#pragma unroll
      for (int m = 0; m < per_lane; ++m) {
        const int i = lane + 32 * m;
        values[r][m] += k[m] * d;
        if (saved_row != nullptr && i < dim) {
          saved_row[i] = values[r][m];
        }
        out_dot += values[r][m] * q[m];
      }
      out_dot = warp_sum(out_dot);
      if (lane == 0) {
        y[j] = out_dot * scale;
      }
    }
  }
  store();
}

} // namespace

Status conv1d_silu_f32(CudaBackend& backend, const TensorView& out, const TensorView& in,
                       const TensorView& state, const TensorView& weight, const TensorView& slots,
                       const TensorView& history) {
  const std::int64_t n = out.shape()[0];
  const std::int64_t channels = out.shape()[1];
  if (n == 0 || channels == 0) {
    return Status::ok();
  }
  if (n > 65535) {
    return Status(StatusCode::kInvalidArgument,
                  "conv1d_silu_f32: " + std::to_string(n) + " rows, more than a grid's 65535");
  }
  const int width = static_cast<int>(weight.shape()[1]);
  if (width < 1 || width - 1 > kMaxConvHistory) {
    return Status(StatusCode::kInvalidArgument, "conv1d_silu_f32: a width of " +
                                                    std::to_string(width) + ", beyond " +
                                                    std::to_string(kMaxConvHistory + 1));
  }
  constexpr int kThreads = 256;
  const dim3 grid(static_cast<unsigned>((channels + kThreads - 1) / kThreads),
                  static_cast<unsigned>(n));
  conv1d_silu_f32_kernel<<<grid, kThreads, 0, backend.stream()>>>(
      static_cast<float*>(out.data()), static_cast<const float*>(in.data()), in.strides()[0],
      static_cast<const float*>(state.data()), state.shape()[0],
      static_cast<const float*>(weight.data()), static_cast<const std::int32_t*>(slots.data()),
      channels, width, history.rank() != 0 ? static_cast<float*>(history.data()) : nullptr);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  conv_state_kernel<<<grid, kThreads, 0, backend.stream()>>>(
      static_cast<const float*>(in.data()), in.strides()[0], static_cast<float*>(state.data()),
      state.shape()[0], static_cast<const std::int32_t*>(slots.data()), channels, width, n);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

Status gated_delta_step_f32(CudaBackend& backend, const TensorView& out, const TensorView& conv,
                            const TensorView& beta_alpha, const TensorView& dt_bias,
                            const TensorView& a, const TensorView& state, const TensorView& slots,
                            std::int64_t key_heads, float eps, const TensorView& history) {
  const std::int64_t n = out.shape()[0];
  const std::int64_t value_heads = out.shape()[1];
  const std::int64_t dim = out.shape()[2];
  if (n == 0) {
    return Status::ok();
  }
  if (value_heads > 65535) {
    return Status(StatusCode::kInvalidArgument, "gated_delta_step_f32: too many heads");
  }
  const dim3 grid(static_cast<unsigned>((dim + kRowsPerBlock - 1) / kRowsPerBlock),
                  static_cast<unsigned>(value_heads));
  const auto launch = [&](auto kernel) {
    kernel<<<grid, kWarps * 32, 0, backend.stream()>>>(
        static_cast<float*>(out.data()), static_cast<const float*>(conv.data()), conv.shape()[1],
        static_cast<const float*>(beta_alpha.data()), static_cast<const float*>(dt_bias.data()),
        static_cast<const float*>(a.data()), static_cast<float*>(state.data()), state.shape()[0],
        static_cast<const std::int32_t*>(slots.data()), static_cast<int>(n),
        static_cast<int>(key_heads), static_cast<int>(value_heads), static_cast<int>(dim), eps,
        history.rank() != 0 ? static_cast<float*>(history.data()) : nullptr);
  };
  static_assert(kMaxPerLane == 8);
  switch ((dim + 31) / 32) {
  case 1:
    launch(gated_delta_step_f32_kernel<1>);
    break;
  case 2:
    launch(gated_delta_step_f32_kernel<2>);
    break;
  case 3:
    launch(gated_delta_step_f32_kernel<3>);
    break;
  case 4:
    launch(gated_delta_step_f32_kernel<4>);
    break;
  case 5:
    launch(gated_delta_step_f32_kernel<5>);
    break;
  case 6:
    launch(gated_delta_step_f32_kernel<6>);
    break;
  case 7:
    launch(gated_delta_step_f32_kernel<7>);
    break;
  default:
    launch(gated_delta_step_f32_kernel<8>);
    break;
  }
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace cookillm::cuda
