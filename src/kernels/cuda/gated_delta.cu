#include "core/cuda_check.hpp"
#include "kernels/cuda/gated_delta.hpp"
#include "kernels/cuda/launch.hpp"
#include "kernels/gated_delta.hpp"

#include <cstdint>

#include <cuda_bf16.h>

namespace cookillm::cuda {
namespace {

constexpr int kConvThreads = 256;
constexpr int kDeltaWarps = 4;
constexpr int kKeysPerLane = static_cast<int>(kMaxDeltaKeyDim / 32);

// One thread per (token, channel). The window is the state's history then the new input, summed
// oldest first in float32; the history then moves up by one.
__global__ void causal_conv1d_update_kernel(__nv_bfloat16* __restrict__ out,
                                            const __nv_bfloat16* __restrict__ in,
                                            std::int64_t in_stride, __nv_bfloat16* state,
                                            const __nv_bfloat16* __restrict__ weight,
                                            const std::int32_t* __restrict__ slots,
                                            std::int64_t state_slots, std::int64_t tokens,
                                            std::int64_t channels, int width) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < tokens * channels; i += stride) {
    const std::int64_t t = i / channels;
    const std::int64_t c = i % channels;
    const std::int32_t slot = slots[t];
    if (slot < 0) {
      out[i] = __float2bfloat16_rn(0.0f);
      continue;
    }
    if (slot >= state_slots) {
      out[i] = __float2bfloat16_rn(__int_as_float(0x7fc00000));
      continue;
    }
    const int history = width - 1;
    __nv_bfloat16* window = state + (static_cast<std::int64_t>(slot) * channels + c) * history;
    const __nv_bfloat16 newest = in[t * in_stride + c];
    const __nv_bfloat16* w = weight + c * width;
    float acc = 0.0f;
    for (int j = 0; j < history; ++j) {
      acc = __fadd_rn(acc, __fmul_rn(__bfloat162float(w[j]), __bfloat162float(window[j])));
    }
    acc = __fadd_rn(acc, __fmul_rn(__bfloat162float(w[history]), __bfloat162float(newest)));
    out[i] = __float2bfloat16_rn(__fdiv_rn(acc, 1.0f + expf(-acc)));
    for (int j = 0; j + 1 < history; ++j) {
      window[j] = window[j + 1];
    }
    window[history - 1] = newest;
  }
}

__device__ inline float warp_sum(float value) {
  for (int offset = 16; offset > 0; offset /= 2) {
    value += __shfl_xor_sync(0xffffffffu, value, offset);
  }
  return value;
}

// Loads one head's key_dim values into this lane's share (lane, lane + 32, ...) and l2 normalizes
// them across the warp.
__device__ inline void load_normalized(float (&x)[kKeysPerLane], const __nv_bfloat16* row,
                                       int key_dim, int lane) {
  float sum = 0.0f;
  for (int m = 0; m < kKeysPerLane; ++m) {
    const int i = lane + 32 * m;
    x[m] = i < key_dim ? __bfloat162float(row[i]) : 0.0f;
    sum = __fadd_rn(sum, __fmul_rn(x[m], x[m]));
  }
  const float norm = sqrtf(__fadd_rn(warp_sum(sum), 1e-6f));
  for (int m = 0; m < kKeysPerLane; ++m) {
    x[m] = __fdiv_rn(x[m], norm);
  }
}

// One block per (token, value head). Each warp keeps the normalized q and k of the head in
// registers and walks its share of the state's rows (one row per value element): a lane holds the
// keys lane, lane + 32, ..., so a row is read and written once, coalesced, and its two dot
// products are warp sums.
__global__ void gated_delta_rule_decode_kernel(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ qkv, std::int64_t qkv_stride,
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ a_log, const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ state, const std::int32_t* __restrict__ slots, std::int64_t state_slots,
    int key_heads, int value_heads, int key_dim, int value_dim, float scale) {
  const std::int64_t t = blockIdx.x / value_heads;
  const int hv = static_cast<int>(blockIdx.x % value_heads);
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  __nv_bfloat16* out_row = out + (t * value_heads + hv) * value_dim;
  const std::int32_t slot = slots[t];
  if (slot < 0 || slot >= state_slots) {
    const float fill = slot < 0 ? 0.0f : __int_as_float(0x7fc00000);
    for (int v = threadIdx.x; v < value_dim; v += blockDim.x) {
      out_row[v] = __float2bfloat16_rn(fill);
    }
    return;
  }
  const int h = hv / (value_heads / key_heads);
  const __nv_bfloat16* row = qkv + t * qkv_stride;
  float q[kKeysPerLane];
  float k[kKeysPerLane];
  load_normalized(q, row + h * key_dim, key_dim, lane);
  load_normalized(k, row + (key_heads + h) * key_dim, key_dim, lane);
  for (int m = 0; m < kKeysPerLane; ++m) {
    q[m] = __fmul_rn(q[m], scale);
  }

  const float x =
      __fadd_rn(__bfloat162float(a[t * value_heads + hv]), __bfloat162float(dt_bias[hv]));
  const float softplus = x <= 20.0f ? logf(1.0f + expf(x)) : x;
  const float decay = expf(__fmul_rn(-expf(__bfloat162float(a_log[hv])), softplus));
  const float beta = __bfloat162float(__float2bfloat16_rn(
      __fdiv_rn(1.0f, 1.0f + expf(-__bfloat162float(b[t * value_heads + hv])))));
  const __nv_bfloat16* v_row = row + 2 * key_heads * key_dim + hv * value_dim;
  float* head =
      state + ((static_cast<std::int64_t>(slot) * value_heads + hv) * value_dim) * key_dim;

  for (int vi = warp; vi < value_dim; vi += kDeltaWarps) {
    float* srow = head + static_cast<std::int64_t>(vi) * key_dim;
    float s[kKeysPerLane];
    float kv = 0.0f;
    for (int m = 0; m < kKeysPerLane; ++m) {
      const int i = lane + 32 * m;
      s[m] = i < key_dim ? __fmul_rn(srow[i], decay) : 0.0f;
      kv = __fadd_rn(kv, __fmul_rn(s[m], k[m]));
    }
    const float u = __fmul_rn(__fsub_rn(__bfloat162float(v_row[vi]), warp_sum(kv)), beta);
    float o = 0.0f;
    for (int m = 0; m < kKeysPerLane; ++m) {
      const int i = lane + 32 * m;
      s[m] = __fadd_rn(s[m], __fmul_rn(u, k[m]));
      o = __fadd_rn(o, __fmul_rn(s[m], q[m]));
      if (i < key_dim) {
        srow[i] = s[m];
      }
    }
    o = warp_sum(o);
    if (lane == 0) {
      out_row[vi] = __float2bfloat16_rn(o);
    }
  }
}

unsigned blocks_for(std::int64_t count) {
  const std::int64_t wanted = (count + kConvThreads - 1) / kConvThreads;
  return static_cast<unsigned>(wanted < 65535 ? wanted : 65535);
}

} // namespace

Status causal_conv1d_update(CudaBackend& backend, const TensorView& out, const TensorView& in,
                            const TensorView& state, const TensorView& weight,
                            const TensorView& slots) {
  const std::int64_t count = out.numel();
  if (count == 0) {
    return Status::ok();
  }
  causal_conv1d_update_kernel<<<blocks_for(count), kConvThreads, 0, backend.stream()>>>(
      static_cast<__nv_bfloat16*>(out.data()), static_cast<const __nv_bfloat16*>(in.data()),
      in.strides()[0], static_cast<__nv_bfloat16*>(state.data()),
      static_cast<const __nv_bfloat16*>(weight.data()),
      static_cast<const std::int32_t*>(slots.data()), state.shape()[0], out.shape()[0],
      out.shape()[1], static_cast<int>(weight.shape()[1]));
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

Status gated_delta_rule_decode(CudaBackend& backend, const TensorView& out, const TensorView& qkv,
                               const TensorView& a, const TensorView& b, const TensorView& a_log,
                               const TensorView& dt_bias, const TensorView& state,
                               const TensorView& slots, std::int64_t key_heads, float scale) {
  const std::int64_t blocks = out.shape()[0] * out.shape()[1];
  if (blocks == 0) {
    return Status::ok();
  }
  COOKILLM_RETURN_IF_ERROR(check_grid_x(blocks));
  gated_delta_rule_decode_kernel<<<static_cast<unsigned>(blocks), kDeltaWarps * 32, 0,
                                   backend.stream()>>>(
      static_cast<__nv_bfloat16*>(out.data()), static_cast<const __nv_bfloat16*>(qkv.data()),
      qkv.strides()[0], static_cast<const __nv_bfloat16*>(a.data()),
      static_cast<const __nv_bfloat16*>(b.data()), static_cast<const __nv_bfloat16*>(a_log.data()),
      static_cast<const __nv_bfloat16*>(dt_bias.data()), static_cast<float*>(state.data()),
      static_cast<const std::int32_t*>(slots.data()), state.shape()[0], static_cast<int>(key_heads),
      static_cast<int>(out.shape()[1]), static_cast<int>(state.shape()[3]),
      static_cast<int>(out.shape()[2]), scale);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace cookillm::cuda
