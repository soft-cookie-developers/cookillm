#include "kernels/kv_q4_0.hpp"

#include "cookillm/config.hpp"
#include "kernels/attention_f16kv.hpp"
#include "kernels/checks.hpp"
#include "kernels/host/kv_q4_0.hpp"
#include "kernels/q4_0.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#include "kernels/cuda/kv_q4_0.hpp"
#endif

#include <cstdint>
#include <string>

namespace cookillm {

using kernel_checks::check_shape;
using kernel_checks::check_strided_rows;
using kernel_checks::check_tensor;
using kernel_checks::invalid;
using kernel_checks::unsupported;

namespace {

Status check_head_dim(std::int64_t dim, const char* kernel) {
  if (dim % 64 != 0 || dim <= 0 || dim > kMaxAttentionHeadDim) {
    return invalid(kernel, "head size " + std::to_string(dim) + " must be a multiple of 64 up to " +
                               std::to_string(kMaxAttentionHeadDim));
  }
  return Status::ok();
}

Status check_caches(const Backend& backend, const TensorView& k_cache, const TensorView& v_cache,
                    const char* kernel) {
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, k_cache, kernel, "k_cache", DType::kU8, 4));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, v_cache, kernel, "v_cache", DType::kU8, 4));
  COOKILLM_RETURN_IF_ERROR(check_shape(v_cache, k_cache.shape(), kernel, "v_cache"));
  if (k_cache.shape()[3] % kQ4_0BlockBytes != 0) {
    return invalid(kernel, "a cache head of " + std::to_string(k_cache.shape()[3]) +
                               " bytes is not whole q4_0 blocks");
  }
  return check_head_dim(q4_0_values(k_cache.shape()[3]), kernel);
}

Status check_rows(const Backend& backend, const TensorView& slots, const TensorView& positions,
                  std::int64_t n, const char* kernel) {
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, slots, kernel, "slots", DType::kI32, 1));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, positions, kernel, "positions", DType::kI32, 1));
  COOKILLM_RETURN_IF_ERROR(check_shape(slots, Dims({n}), kernel, "slots"));
  return check_shape(positions, Dims({n}), kernel, "positions");
}

} // namespace

std::int64_t key_rotation_block(std::int64_t head_dim) {
  std::int64_t block = 64;
  while (head_dim % (2 * block) == 0) {
    block *= 2;
  }
  return block;
}

Status write_kv_q4_0(Backend& backend, const TensorView& k_cache, const TensorView& v_cache,
                     const TensorView& k, const TensorView& v, const TensorView& slots,
                     const TensorView& positions) {
  constexpr const char* kName = "write_kv_q4_0";
  COOKILLM_RETURN_IF_ERROR(check_caches(backend, k_cache, v_cache, kName));
  COOKILLM_RETURN_IF_ERROR(check_strided_rows(backend, k, kName, "k", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_strided_rows(backend, v, kName, "v", DType::kF32, 3));
  const std::int64_t n = k.shape()[0];
  COOKILLM_RETURN_IF_ERROR(
      check_shape(k, Dims({n, k_cache.shape()[2], q4_0_values(k_cache.shape()[3])}), kName, "k"));
  COOKILLM_RETURN_IF_ERROR(check_shape(v, k.shape(), kName, "v"));
  COOKILLM_RETURN_IF_ERROR(check_rows(backend, slots, positions, n, kName));
  switch (backend.device()) {
  case Device::kHost:
    return host::write_kv_q4_0(k_cache, v_cache, k, v, slots, positions);
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::write_kv_q4_0(static_cast<CudaBackend&>(backend), k_cache, v_cache, k, v, slots,
                               positions);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

Status rotate_heads_f32(Backend& backend, const TensorView& x, std::int64_t block) {
  constexpr const char* kName = "rotate_heads_f32";
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, x, kName, "x", DType::kF32, 3));
  const std::int64_t dim = x.shape()[2];
  COOKILLM_RETURN_IF_ERROR(check_head_dim(dim, kName));
  if (block < 32 || block > dim || (block & (block - 1)) != 0) {
    return invalid(kName, "a block of " + std::to_string(block) +
                              " is not a power of two from 32 to the head size " +
                              std::to_string(dim));
  }
  switch (backend.device()) {
  case Device::kHost:
    host::rotate_heads_f32(x, block);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::rotate_heads_f32(static_cast<CudaBackend&>(backend), x, block);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

Status attention_decode_q4kv(Backend& backend, const TensorView& out, const TensorView& q,
                             const TensorView& k_cache, const TensorView& v_cache,
                             const TensorView& slots, const TensorView& positions, float scale,
                             const TensorView& workspace, const TensorView& selected,
                             const TensorView& counts) {
  constexpr const char* kName = "attention_decode_q4kv";
  COOKILLM_RETURN_IF_ERROR(check_caches(backend, k_cache, v_cache, kName));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, q, kName, "q", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, out, kName, "out", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_shape(out, q.shape(), kName, "out"));
  const std::int64_t n = q.shape()[0];
  const std::int64_t heads = q.shape()[1];
  const std::int64_t kv_heads = k_cache.shape()[2];
  if (q.shape()[2] != q4_0_values(k_cache.shape()[3])) {
    return invalid(kName, "head size " + std::to_string(q.shape()[2]) +
                              " does not match the cache's " +
                              std::to_string(q4_0_values(k_cache.shape()[3])));
  }
  if (kv_heads == 0 || heads % kv_heads != 0) {
    return invalid(kName, std::to_string(heads) + " heads do not divide among " +
                              std::to_string(kv_heads) + " kv heads");
  }
  COOKILLM_RETURN_IF_ERROR(check_rows(backend, slots, positions, n, kName));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, workspace, kName, "workspace", DType::kU8, 1));
  const std::int64_t needed = attention_decode_workspace_bytes(n, heads, q.shape()[2]);
  if (workspace.shape()[0] < needed ||
      reinterpret_cast<std::uintptr_t>(workspace.data()) % alignof(float) != 0) {
    return invalid(kName, "workspace needs " + std::to_string(needed) +
                              " bytes, 4-byte aligned; it has " +
                              std::to_string(workspace.shape()[0]));
  }
  if (selected.rank() != 0 || counts.rank() != 0) {
    COOKILLM_RETURN_IF_ERROR(check_tensor(backend, selected, kName, "selected", DType::kI32, 2));
    COOKILLM_RETURN_IF_ERROR(check_tensor(backend, counts, kName, "counts", DType::kI32, 1));
    COOKILLM_RETURN_IF_ERROR(
        check_shape(selected, Dims({n, selected.shape()[1]}), kName, "selected"));
    COOKILLM_RETURN_IF_ERROR(check_shape(counts, Dims({n}), kName, "counts"));
  }
  switch (backend.device()) {
  case Device::kHost:
    return host::attention_decode_q4kv(out, q, k_cache, v_cache, slots, positions, scale, selected,
                                       counts);
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::attention_decode_q4kv(static_cast<CudaBackend&>(backend), out, q, k_cache, v_cache,
                                       slots, positions, scale, workspace, selected, counts);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

} // namespace cookillm
