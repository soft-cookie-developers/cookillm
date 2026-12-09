#include "kernels/attention_f16kv.hpp"

#include "cookillm/config.hpp"
#include "kernels/checks.hpp"
#include "kernels/host/attention_f16kv.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#include "kernels/cuda/attention_f16kv.hpp"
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

Status check_caches(const Backend& backend, const TensorView& k_cache, const TensorView& v_cache,
                    const char* kernel) {
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, k_cache, kernel, "k_cache", DType::kF16, 4));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, v_cache, kernel, "v_cache", DType::kF16, 4));
  return check_shape(v_cache, k_cache.shape(), kernel, "v_cache");
}

Status check_rows(const Backend& backend, const TensorView& slots, const TensorView& positions,
                  std::int64_t n, const char* kernel) {
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, slots, kernel, "slots", DType::kI32, 1));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, positions, kernel, "positions", DType::kI32, 1));
  COOKILLM_RETURN_IF_ERROR(check_shape(slots, Dims({n}), kernel, "slots"));
  return check_shape(positions, Dims({n}), kernel, "positions");
}

} // namespace

Status write_kv_f16(Backend& backend, const TensorView& k_cache, const TensorView& v_cache,
                    const TensorView& k, const TensorView& v, const TensorView& slots,
                    const TensorView& positions) {
  constexpr const char* kName = "write_kv_f16";
  COOKILLM_RETURN_IF_ERROR(check_caches(backend, k_cache, v_cache, kName));
  COOKILLM_RETURN_IF_ERROR(check_strided_rows(backend, k, kName, "k", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_strided_rows(backend, v, kName, "v", DType::kF32, 3));
  const std::int64_t n = k.shape()[0];
  COOKILLM_RETURN_IF_ERROR(
      check_shape(k, Dims({n, k_cache.shape()[2], k_cache.shape()[3]}), kName, "k"));
  COOKILLM_RETURN_IF_ERROR(check_shape(v, k.shape(), kName, "v"));
  COOKILLM_RETURN_IF_ERROR(check_rows(backend, slots, positions, n, kName));
  switch (backend.device()) {
  case Device::kHost:
    return host::write_kv_f16(k_cache, v_cache, k, v, slots, positions);
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::write_kv_f16(static_cast<CudaBackend&>(backend), k_cache, v_cache, k, v, slots,
                              positions);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

std::int64_t attention_decode_workspace_bytes(std::int64_t n, std::int64_t heads,
                                              std::int64_t head_dim) {
  return n * heads * kAttentionSplits * (head_dim + 2) * static_cast<std::int64_t>(sizeof(float));
}

Status attention_decode_f16kv(Backend& backend, const TensorView& out, const TensorView& q,
                              const TensorView& k_cache, const TensorView& v_cache,
                              const TensorView& slots, const TensorView& positions, float scale,
                              const TensorView& workspace, const TensorView& selected,
                              const TensorView& counts) {
  constexpr const char* kName = "attention_decode_f16kv";
  COOKILLM_RETURN_IF_ERROR(check_caches(backend, k_cache, v_cache, kName));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, q, kName, "q", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, out, kName, "out", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_shape(out, q.shape(), kName, "out"));
  const std::int64_t n = q.shape()[0];
  const std::int64_t heads = q.shape()[1];
  const std::int64_t dim = q.shape()[2];
  const std::int64_t kv_heads = k_cache.shape()[2];
  if (dim != k_cache.shape()[3] || dim % 32 != 0 || dim > kMaxAttentionHeadDim) {
    return invalid(kName, "head size " + std::to_string(dim) +
                              " must match the cache and be a multiple of 32 up to " +
                              std::to_string(kMaxAttentionHeadDim));
  }
  if (kv_heads == 0 || heads % kv_heads != 0) {
    return invalid(kName, std::to_string(heads) + " heads do not divide among " +
                              std::to_string(kv_heads) + " kv heads");
  }
  COOKILLM_RETURN_IF_ERROR(check_rows(backend, slots, positions, n, kName));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, workspace, kName, "workspace", DType::kU8, 1));
  const std::int64_t needed = attention_decode_workspace_bytes(n, heads, dim);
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
    return host::attention_decode_f16kv(out, q, k_cache, v_cache, slots, positions, scale, selected,
                                        counts);
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::attention_decode_f16kv(static_cast<CudaBackend&>(backend), out, q, k_cache,
                                        v_cache, slots, positions, scale, workspace, selected,
                                        counts);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

} // namespace cookillm
