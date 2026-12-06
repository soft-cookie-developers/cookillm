#include "core/cuda_check.hpp"
#include "kernels/cuda/attention.hpp"
#include "kernels/cuda/block_reduce.cuh"
#include "kernels/cuda/launch.hpp"

#include <cstdint>

#include <cuda_bf16.h>

namespace cookillm::cuda {
namespace {

// One block per token; each thread copies values of one head into the slot, for keys and values.
__global__ void
write_kv_cache_kernel(__nv_bfloat16* __restrict__ k_cache, __nv_bfloat16* __restrict__ v_cache,
                      const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
                      std::int64_t k_token, std::int64_t k_head, std::int64_t v_token,
                      std::int64_t v_head, const std::int32_t* __restrict__ slots,
                      std::int64_t capacity, std::int64_t heads, std::int64_t head_dim) {
  const std::int64_t t = blockIdx.x;
  const std::int64_t slot = slots[t];
  if (slot < 0 || slot >= capacity) {
    return;
  }
  for (std::int64_t index = threadIdx.x; index < heads * head_dim; index += blockDim.x) {
    const std::int64_t h = index / head_dim;
    const std::int64_t d = index % head_dim;
    const std::int64_t destination = slot * heads * head_dim + index;
    k_cache[destination] = k[t * k_token + h * k_head + d];
    v_cache[destination] = v[t * v_token + h * v_head + d];
  }
}

// One block per (sequence, query head), one thread per value of the head. Keys are visited in
// order with an online softmax: the running maximum, the running sum of exp(score - max) and the
// weighted sum of values are rescaled whenever the maximum grows.
__global__ void paged_attention_decode_kernel(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache, const __nv_bfloat16* __restrict__ v_cache,
    const std::int32_t* __restrict__ block_tables, const std::int32_t* __restrict__ context_lens,
    std::int64_t heads, std::int64_t kv_heads, std::int64_t head_dim, std::int64_t blocks,
    std::int64_t block_size, std::int64_t max_blocks, float scale) {
  const std::int64_t s = blockIdx.x / heads;
  const std::int64_t h = blockIdx.x % heads;
  const std::int64_t kv = h / (heads / kv_heads);
  const std::int64_t d = threadIdx.x;
  const bool active = d < head_dim;
  const std::int64_t length = context_lens[s];
  __nv_bfloat16* destination = out + (s * heads + h) * head_dim;
  const __nv_bfloat16 nan = __float2bfloat16_rn(__int_as_float(0x7fc00000));
  if (length < 1 || length > max_blocks * block_size) {
    if (active) {
      destination[d] = nan;
    }
    return;
  }
  const std::int32_t* table = block_tables + s * max_blocks;
  const float query = active ? __bfloat162float(q[(s * heads + h) * head_dim + d]) : 0.0f;

  float max_score = -INFINITY;
  float total = 0.0f;
  float sum = 0.0f;
  for (std::int64_t i = 0; i < length; ++i) {
    const std::int64_t block = table[i / block_size];
    // Every thread reads the same entry, so the whole block leaves together.
    if (block < 0 || block >= blocks) {
      if (active) {
        destination[d] = nan;
      }
      return;
    }
    const std::int64_t position =
        ((block * block_size + i % block_size) * kv_heads + kv) * head_dim;
    const float key = active ? __bfloat162float(k_cache[position + d]) : 0.0f;
    const float score = block_sum(query * key) * scale;
    const float new_max = fmaxf(max_score, score);
    const float rescale = expf(max_score - new_max);
    const float weight = expf(score - new_max);
    total = total * rescale + weight;
    if (active) {
      sum = sum * rescale + weight * __bfloat162float(v_cache[position + d]);
    }
    max_score = new_max;
  }
  if (active) {
    destination[d] = __float2bfloat16_rn(sum / total);
  }
}

} // namespace

Status write_kv_cache(CudaBackend& backend, const TensorView& k_cache, const TensorView& v_cache,
                      const TensorView& k, const TensorView& v, const TensorView& slots) {
  const std::int64_t tokens = slots.shape()[0];
  if (tokens == 0) {
    return Status::ok();
  }
  COOKILLM_RETURN_IF_ERROR(check_grid_x(tokens));
  const std::int64_t heads = k_cache.shape()[2];
  const std::int64_t head_dim = k_cache.shape()[3];
  write_kv_cache_kernel<<<static_cast<unsigned>(tokens), 256, 0, backend.stream()>>>(
      static_cast<__nv_bfloat16*>(k_cache.data()), static_cast<__nv_bfloat16*>(v_cache.data()),
      static_cast<const __nv_bfloat16*>(k.data()), static_cast<const __nv_bfloat16*>(v.data()),
      k.strides()[0], k.strides()[1], v.strides()[0], v.strides()[1],
      static_cast<const std::int32_t*>(slots.data()), k_cache.shape()[0] * k_cache.shape()[1],
      heads, head_dim);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

Status paged_attention_decode(CudaBackend& backend, const TensorView& out, const TensorView& q,
                              const TensorView& k_cache, const TensorView& v_cache,
                              const TensorView& block_tables, const TensorView& context_lens,
                              float scale) {
  const std::int64_t seqs = q.shape()[0];
  const std::int64_t heads = q.shape()[1];
  const std::int64_t head_dim = q.shape()[2];
  if (seqs == 0 || heads == 0) {
    return Status::ok();
  }
  COOKILLM_RETURN_IF_ERROR(check_grid_x(seqs * heads));
  // Whole warps, since block_sum works warp by warp.
  const auto threads = static_cast<unsigned>((head_dim + 31) / 32 * 32);
  paged_attention_decode_kernel<<<static_cast<unsigned>(seqs * heads), threads, 0,
                                  backend.stream()>>>(
      static_cast<__nv_bfloat16*>(out.data()), static_cast<const __nv_bfloat16*>(q.data()),
      static_cast<const __nv_bfloat16*>(k_cache.data()),
      static_cast<const __nv_bfloat16*>(v_cache.data()),
      static_cast<const std::int32_t*>(block_tables.data()),
      static_cast<const std::int32_t*>(context_lens.data()), heads, k_cache.shape()[2], head_dim,
      k_cache.shape()[0], k_cache.shape()[1], block_tables.shape()[1], scale);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace cookillm::cuda
