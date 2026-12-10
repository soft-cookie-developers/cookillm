// llama.cpp's chunked gated delta rule (gated-delta-net-mma.cu, third_party/ggml) on cookiLLM's
// tensors. Its inputs are made by one kernel here with the arithmetic of the ops llama.cpp's
// qwen4exp graph runs before it, at the commit in third_party/ggml/README.md:
//
// - q and k: build_gdn_l2_norm, which is rms_norm_f32 of norm.cu with eps / dk and then the scale
//   by 1 / sqrt(dk), fused or not (the product is the same). For rows of 128 values norm.cu takes
//   its vector path with a block of 32 threads and one float4 per lane, which is what each warp
//   does here.
// - beta: op_sigmoid of unary.cu.
// - the gate: the add of binbcast.cu, op_softplus of unary.cu, then the mul of binbcast.cu.
//
// This file is compiled with -use_fast_math, as llama.cpp compiles those ops, so the math
// functions are the same instructions. The kernel then runs unmodified on a copy of the
// sequence's state, gathered from its slot and written back after, as llama.cpp's graph copies
// the state in and out of its cache (build_rs, then the copy of new_state).

#include "core/cuda_check.hpp"
#include "kernels/cuda/gated_delta_chunked.hpp"
#include "kernels/gated_delta_chunked.hpp"

#include <cmath>
#include <cstdint>

// After cookiLLM's headers: the ggml headers define macros of their own.
#include "common.cuh"
#include "gated-delta-net-mma.cuh"

namespace cookillm::cuda {
namespace {

constexpr std::int64_t kAlign = 256;
constexpr int kDim = static_cast<int>(kGatedDeltaChunkedDim);
static_assert(kDim == 4 * WARP_SIZE, "one float4 per lane covers a head");
constexpr int kInputWarps = 8;
constexpr int kCopyThreads = 256;

std::int64_t aligned(std::int64_t bytes) {
  return (bytes + kAlign - 1) / kAlign * kAlign;
}

// Where each input of the kernel lives in the workspace.
struct Layout {
  std::int64_t q = 0;     // F32 [n, key_heads, dim]
  std::int64_t k = 0;     // F32 [n, key_heads, dim]
  std::int64_t g = 0;     // F32 [n, value_heads]
  std::int64_t beta = 0;  // F32 [n, value_heads]
  std::int64_t state = 0; // F32 [value_heads, dim, dim]
  std::int64_t bytes = 0;
};

Layout layout(std::int64_t n, std::int64_t key_heads, std::int64_t value_heads, std::int64_t dim) {
  const auto floats = [](std::int64_t count) {
    return aligned(count * static_cast<std::int64_t>(sizeof(float)));
  };
  Layout l;
  l.k = l.q + floats(n * key_heads * dim);
  l.g = l.k + floats(n * key_heads * dim);
  l.beta = l.g + floats(n * value_heads);
  l.state = l.beta + floats(n * value_heads);
  l.bytes = l.state + floats(value_heads * dim * dim);
  return l;
}

// One block per token. Warp w normalizes heads w, w + kInputWarps, ... of q then k (the key heads
// of q first, then those of k); the threads then make the gates of the value heads.
__global__ void gdn_inputs_kernel(float* q_out, float* k_out, float* g_out, float* beta_out,
                                  const float* conv, std::int64_t conv_stride,
                                  const float* beta_alpha, const float* dt_bias, const float* a,
                                  int key_heads, int value_heads, float eps, float scale_out) {
  const int t = blockIdx.x;
  const int lane = threadIdx.x % WARP_SIZE;
  const int warp = threadIdx.x / WARP_SIZE;
  const float* row = conv + static_cast<std::int64_t>(t) * conv_stride;
  for (int head = warp; head < 2 * key_heads; head += kInputWarps) {
    const float4 x =
        reinterpret_cast<const float4*>(row + static_cast<std::int64_t>(head) * kDim)[lane];
    // rms_norm_f32's vector path: the lane's sum of squares, the warp's sum, then the scale.
    float tmp = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
    tmp = warp_reduce_sum(tmp);
    const float scale = rsqrtf(tmp / kDim + eps);
    float4 r = make_float4(scale * x.x, scale * x.y, scale * x.z, scale * x.w);
    r.x *= scale_out;
    r.y *= scale_out;
    r.z *= scale_out;
    r.w *= scale_out;
    const bool is_q = head < key_heads;
    float* out =
        (is_q ? q_out : k_out) +
        (static_cast<std::int64_t>(t) * key_heads + (is_q ? head : head - key_heads)) * kDim;
    reinterpret_cast<float4*>(out)[lane] = r;
  }
  const float* ba = beta_alpha + static_cast<std::int64_t>(t) * 2 * value_heads;
  for (int h = threadIdx.x; h < value_heads; h += blockDim.x) {
    const std::int64_t at = static_cast<std::int64_t>(t) * value_heads + h;
    beta_out[at] = 1.0f / (1.0f + expf(-ba[h]));
    const float biased = ba[value_heads + h] + dt_bias[h];
    const float softplus = (biased > 20.0f) ? biased : log1pf(expf(biased));
    g_out[at] = softplus * a[h];
  }
}

// copy (count floats) = the state of slots[0]; NaN when the slot is outside the state.
__global__ void gather_state_kernel(float4* copy, const float4* state, std::int64_t slot_count,
                                    const std::int32_t* slots, std::int64_t count4) {
  const std::int32_t slot = slots[0];
  const bool valid = slot >= 0 && slot < slot_count;
  const float nan = __int_as_float(0x7fc00000);
  const float4* from = state + (valid ? static_cast<std::int64_t>(slot) * count4 : 0);
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count4; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    copy[i] = valid ? from[i] : make_float4(nan, nan, nan, nan);
  }
}

// The state of slots[0] = copy; nothing when the slot is outside the state.
__global__ void scatter_state_kernel(float4* state, const float4* copy, std::int64_t slot_count,
                                     const std::int32_t* slots, std::int64_t count4) {
  const std::int32_t slot = slots[0];
  if (slot < 0 || slot >= slot_count) {
    return;
  }
  float4* to = state + static_cast<std::int64_t>(slot) * count4;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count4; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    to[i] = copy[i];
  }
}

// The kernel's arguments for one sequence of n tokens, as ggml_cuda_gdn_mma_args_from_tensor
// fills them from the tensors of llama.cpp's graph, whose q and k are contiguous [dim, key_heads,
// n], v a view of the convolution's rows, and g and beta contiguous [1, value_heads, n].
ggml_cuda_gdn_mma_args mma_args(const float* q, const float* k, const float* v,
                                std::int64_t v_stride, const float* g, const float* beta,
                                float* state, float* out, std::int64_t n, std::int64_t key_heads,
                                std::int64_t value_heads) {
  ggml_cuda_gdn_mma_args args{};
  args.q = q;
  args.k = k;
  args.v = v;
  args.g = g;
  args.beta = beta;
  args.state = state;
  args.dst = out;
  args.state_out = state; // in place: each thread reads and writes the same state elements
  args.H = value_heads;
  args.H_k = key_heads;
  args.n_tokens = n;
  args.n_seqs = 1;
  args.rq3 = 1;
  args.sq1 = kDim;
  args.sq2 = key_heads * kDim;
  args.sq3 = n * key_heads * kDim;
  args.sv1 = kDim;
  args.sv2 = v_stride;
  args.sv3 = n * v_stride;
  args.sb1 = 1;
  args.sb2 = value_heads;
  args.sb3 = n * value_heads;
  args.scale = 1.0f / sqrtf(static_cast<float>(kDim));
  args.eligible = true;
  return args;
}

unsigned copy_blocks(std::int64_t count4) {
  return static_cast<unsigned>((count4 + kCopyThreads - 1) / kCopyThreads);
}

} // namespace

bool gated_delta_chunked_supported(std::int64_t key_heads, std::int64_t value_heads,
                                   std::int64_t dim) {
  if (dim != kDim) {
    return false;
  }
  // Any non-null state output: the check reads the shapes and the device.
  float placeholder = 0.0f;
  ggml_cuda_gdn_mma_args args =
      mma_args(&placeholder, &placeholder, &placeholder, 0, &placeholder, &placeholder,
               &placeholder, &placeholder, kGatedDeltaChunkedMinTokens, key_heads, value_heads);
  return ggml_cuda_gdn_mma_supported(ggml_cuda_get_device(), args);
}

std::int64_t gated_delta_chunked_workspace_bytes(std::int64_t n, std::int64_t key_heads,
                                                 std::int64_t value_heads, std::int64_t dim) {
  return layout(n, key_heads, value_heads, dim).bytes;
}

Status gated_delta_chunked_f32(CudaBackend& backend, const TensorView& out, const TensorView& conv,
                               const TensorView& beta_alpha, const TensorView& dt_bias,
                               const TensorView& a, const TensorView& state,
                               const TensorView& slots, std::int64_t key_heads, float eps,
                               const TensorView& workspace) {
  const std::int64_t n = out.shape()[0];
  const std::int64_t value_heads = out.shape()[1];
  const Layout l = layout(n, key_heads, value_heads, kDim);
  auto* base = static_cast<char*>(workspace.data());
  auto* q = reinterpret_cast<float*>(base + l.q);
  auto* k = reinterpret_cast<float*>(base + l.k);
  auto* g = reinterpret_cast<float*>(base + l.g);
  auto* beta = reinterpret_cast<float*>(base + l.beta);
  auto* copy = reinterpret_cast<float*>(base + l.state);
  const std::int64_t conv_stride = conv.strides()[0];
  const auto* conv_data = static_cast<const float*>(conv.data());
  const auto* slot_data = static_cast<const std::int32_t*>(slots.data());
  const std::int64_t count4 = value_heads * kDim * kDim / 4;
  cudaStream_t stream = backend.stream();

  gdn_inputs_kernel<<<static_cast<unsigned>(n), kInputWarps * WARP_SIZE, 0, stream>>>(
      q, k, g, beta, conv_data, conv_stride, static_cast<const float*>(beta_alpha.data()),
      static_cast<const float*>(dt_bias.data()), static_cast<const float*>(a.data()),
      static_cast<int>(key_heads), static_cast<int>(value_heads), eps / static_cast<float>(kDim),
      1.0f / sqrtf(static_cast<float>(kDim)));
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  gather_state_kernel<<<copy_blocks(count4), kCopyThreads, 0, stream>>>(
      reinterpret_cast<float4*>(copy), static_cast<const float4*>(state.data()), state.shape()[0],
      slot_data, count4);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());

  const ggml_cuda_gdn_mma_args args =
      mma_args(q, k, conv_data + 2 * key_heads * kDim, conv_stride, g, beta, copy,
               static_cast<float*>(out.data()), n, key_heads, value_heads);
  if (!ggml_cuda_gdn_mma_launch(ggml_cuda_get_device(), args, stream)) {
    return Status(StatusCode::kInvalidArgument,
                  "gated_delta_chunked_f32: llama.cpp's kernel does not take these shapes here");
  }

  scatter_state_kernel<<<copy_blocks(count4), kCopyThreads, 0, stream>>>(
      static_cast<float4*>(state.data()), reinterpret_cast<const float4*>(copy), state.shape()[0],
      slot_data, count4);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace cookillm::cuda
