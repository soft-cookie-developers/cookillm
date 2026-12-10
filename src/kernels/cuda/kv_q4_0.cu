#include "core/cuda_check.hpp"
#include "kernels/cuda/attention_decode.cuh"
#include "kernels/cuda/kv_q4_0.hpp"
#include "kernels/cuda/launch.hpp"
#include "kernels/cuda/q4_0_block.cuh"
#include "kernels/cuda/warp_hadamard.cuh"
#include "kernels/kv_q4_0.hpp"
#include "kernels/q4_0.hpp"

#include <cstdint>

namespace cookillm::cuda {
namespace {

constexpr int kHeadWarps = 4;

// A q4_0 cache [slots, capacity, kv_heads, q4_0_bytes(dim)].
struct Q4Cache {
  const std::uint8_t* data;
  int kv_heads;
  std::int64_t head_bytes;
  __device__ const std::uint8_t* head(std::int64_t row, int kvh) const {
    return data + (row * kv_heads + kvh) * head_bytes;
  }
  __device__ float value(const std::uint8_t* head, int i) const {
    return q4_0_value(head + i / 32 * kQ4_0BlockBytes, i % 32);
  }
};

// Warp w of block b takes head (b * kHeadWarps + w) of the 2 * n * kv_heads written: the keys'
// heads, then the values'. Lane l holds values l + 32 m of the head, so block m of the head's
// q4_0 blocks is the warp's v[m].
template <int per_lane>
__global__ void write_kv_q4_0_kernel(std::uint8_t* k_cache, std::uint8_t* v_cache, const float* k,
                                     std::int64_t k_token_stride, std::int64_t k_head_stride,
                                     const float* v, std::int64_t v_token_stride,
                                     std::int64_t v_head_stride, const std::int32_t* slots,
                                     const std::int32_t* positions, std::int64_t slot_count,
                                     std::int64_t capacity, int kv_heads, int key_block,
                                     std::int64_t heads_written) {
  const std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * kHeadWarps + threadIdx.x / 32;
  if (index >= heads_written) {
    return;
  }
  const int lane = threadIdx.x % 32;
  const bool values = index >= heads_written / 2;
  const std::int64_t head_index = values ? index - heads_written / 2 : index;
  const std::int64_t t = head_index / kv_heads;
  const int h = static_cast<int>(head_index % kv_heads);
  const std::int32_t slot = slots[t];
  const std::int32_t pos = positions[t];
  if (slot < 0 || slot >= slot_count || pos < 0 || pos >= capacity) {
    return;
  }
  const float* in = values ? v + t * v_token_stride + h * v_head_stride
                           : k + t * k_token_stride + h * k_head_stride;
  float x[per_lane];
#pragma unroll
  for (int m = 0; m < per_lane; ++m) {
    x[m] = in[lane + 32 * m];
  }
  warp_hadamard(x, values ? static_cast<int>(kValueRotationBlock) : key_block);
  constexpr std::int64_t head_bytes = per_lane * kQ4_0BlockBytes;
  std::uint8_t* to =
      (values ? v_cache : k_cache) +
      ((static_cast<std::int64_t>(slot) * capacity + pos) * kv_heads + h) * head_bytes;
#pragma unroll
  for (int m = 0; m < per_lane; ++m) {
    quantize_q4_0_warp(x[m], to + m * kQ4_0BlockBytes);
  }
}

// Warp w of block b turns head (b * kHeadWarps + w) of x in place.
template <int per_lane>
__global__ void rotate_heads_kernel(float* x, int block, std::int64_t heads) {
  const std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * kHeadWarps + threadIdx.x / 32;
  if (index >= heads) {
    return;
  }
  const int lane = threadIdx.x % 32;
  float* head = x + index * 32 * per_lane;
  float v[per_lane];
#pragma unroll
  for (int m = 0; m < per_lane; ++m) {
    v[m] = head[lane + 32 * m];
  }
  warp_hadamard(v, block);
#pragma unroll
  for (int m = 0; m < per_lane; ++m) {
    head[lane + 32 * m] = v[m];
  }
}

// Calls launch.template operator()<per_lane>() for a head of `dim` values, a multiple of 64 up
// to 256.
template <typename Launch> Status by_head_size(std::int64_t dim, Launch launch) {
  switch (dim / 32) {
  case 2:
    launch.template operator()<2>();
    break;
  case 4:
    launch.template operator()<4>();
    break;
  case 6:
    launch.template operator()<6>();
    break;
  default:
    static_assert(kMaxPerLane == 8, "one case per head size");
    launch.template operator()<8>();
    break;
  }
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

unsigned blocks_for_heads(std::int64_t heads) {
  return static_cast<unsigned>((heads + kHeadWarps - 1) / kHeadWarps);
}

} // namespace

Status write_kv_q4_0(CudaBackend& backend, const TensorView& k_cache, const TensorView& v_cache,
                     const TensorView& k, const TensorView& v, const TensorView& slots,
                     const TensorView& positions) {
  const std::int64_t heads_written = 2 * k.shape()[0] * k.shape()[1];
  if (heads_written == 0) {
    return Status::ok();
  }
  const std::int64_t dim = k.shape()[2];
  COOKILLM_RETURN_IF_ERROR(check_grid_x(blocks_for_heads(heads_written)));
  return by_head_size(dim, [&]<int per_lane>() {
    write_kv_q4_0_kernel<per_lane>
        <<<blocks_for_heads(heads_written), kHeadWarps * 32, 0, backend.stream()>>>(
            static_cast<std::uint8_t*>(k_cache.data()), static_cast<std::uint8_t*>(v_cache.data()),
            static_cast<const float*>(k.data()), k.strides()[0], k.strides()[1],
            static_cast<const float*>(v.data()), v.strides()[0], v.strides()[1],
            static_cast<const std::int32_t*>(slots.data()),
            static_cast<const std::int32_t*>(positions.data()), k_cache.shape()[0],
            k_cache.shape()[1], static_cast<int>(k_cache.shape()[2]),
            static_cast<int>(key_rotation_block(dim)), heads_written);
  });
}

Status rotate_heads_f32(CudaBackend& backend, const TensorView& x, std::int64_t block) {
  const std::int64_t heads = x.shape()[0] * x.shape()[1];
  if (heads == 0) {
    return Status::ok();
  }
  COOKILLM_RETURN_IF_ERROR(check_grid_x(blocks_for_heads(heads)));
  return by_head_size(x.shape()[2], [&]<int per_lane>() {
    rotate_heads_kernel<per_lane>
        <<<blocks_for_heads(heads), kHeadWarps * 32, 0, backend.stream()>>>(
            static_cast<float*>(x.data()), static_cast<int>(block), heads);
  });
}

Status attention_decode_q4kv(CudaBackend& backend, const TensorView& out, const TensorView& q,
                             const TensorView& k_cache, const TensorView& v_cache,
                             const TensorView& slots, const TensorView& positions, float scale,
                             const TensorView& workspace, const TensorView& selected,
                             const TensorView& counts) {
  const auto kv_heads = static_cast<int>(k_cache.shape()[2]);
  const std::int64_t head_bytes = k_cache.shape()[3];
  return launch_attention_decode(
      backend, out, q,
      Q4Cache{static_cast<const std::uint8_t*>(k_cache.data()), kv_heads, head_bytes},
      Q4Cache{static_cast<const std::uint8_t*>(v_cache.data()), kv_heads, head_bytes},
      k_cache.shape()[0], k_cache.shape()[1], kv_heads, slots, positions, scale, workspace,
      selected, counts, "attention_decode_q4kv");
}

} // namespace cookillm::cuda
