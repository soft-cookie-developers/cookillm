#include "kernels/qsa_indexer.hpp"

#include "cookillm/config.hpp"
#include "kernels/checks.hpp"
#include "kernels/host/qsa_indexer.hpp"
#include "kernels/q4_0.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#include "kernels/cuda/qsa_indexer.hpp"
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

Status check_cache(const Backend& backend, const TensorView& cache, const char* kernel) {
  const DType dtype = cache.dtype() == DType::kU8 ? DType::kU8 : DType::kF16;
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, cache, kernel, "cache", dtype, 4));
  if (cache.shape()[2] != 2) {
    return invalid(kernel, "cache " + cache.shape().to_string() +
                               " must hold a raw and a pooled key per position");
  }
  if (dtype == DType::kU8 && cache.shape()[3] % kQ4_0BlockBytes != 0) {
    return invalid(kernel, "a q4_0 cache key of " + std::to_string(cache.shape()[3]) +
                               " bytes is not whole blocks");
  }
  return Status::ok();
}

Status check_rows(const Backend& backend, const TensorView& slots, const TensorView& positions,
                  std::int64_t n, const char* kernel) {
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, slots, kernel, "slots", DType::kI32, 1));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, positions, kernel, "positions", DType::kI32, 1));
  COOKILLM_RETURN_IF_ERROR(check_shape(slots, Dims({n}), kernel, "slots"));
  return check_shape(positions, Dims({n}), kernel, "positions");
}

Status check_ratio(int ratio, const char* kernel) {
  if (ratio < 2) {
    return invalid(kernel, "ratio " + std::to_string(ratio) + " must be above 1");
  }
  return Status::ok();
}

} // namespace

std::int64_t qsa_key_size(const TensorView& cache) {
  return cache.dtype() == DType::kU8 ? q4_0_values(cache.shape()[3]) : cache.shape()[3];
}

Status qsa_write_keys(Backend& backend, const TensorView& cache, const TensorView& keys,
                      const TensorView& slots, const TensorView& positions, const TensorView& norm,
                      float eps, int ratio, std::int64_t rotary_dim, float base) {
  constexpr const char* kName = "qsa_write_keys";
  COOKILLM_RETURN_IF_ERROR(check_cache(backend, cache, kName));
  const std::int64_t dim = qsa_key_size(cache);
  COOKILLM_RETURN_IF_ERROR(check_strided_rows(backend, keys, kName, "keys", DType::kF32, 2));
  const std::int64_t n = keys.shape()[0];
  COOKILLM_RETURN_IF_ERROR(check_shape(keys, Dims({n, dim}), kName, "keys"));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, norm, kName, "norm", DType::kF32, 2));
  COOKILLM_RETURN_IF_ERROR(check_shape(norm, Dims({1, dim}), kName, "norm"));
  COOKILLM_RETURN_IF_ERROR(check_rows(backend, slots, positions, n, kName));
  COOKILLM_RETURN_IF_ERROR(check_ratio(ratio, kName));
  if (dim > 1024 || dim % 32 != 0) {
    return invalid(kName,
                   "key size " + std::to_string(dim) + " must be a multiple of 32 up to 1024");
  }
  if (rotary_dim <= 0 || rotary_dim % 2 != 0 || rotary_dim > dim) {
    return invalid(kName, "rotary_dim " + std::to_string(rotary_dim) +
                              " is not a positive even count within the key");
  }
  if (!(eps > 0.0f) || !(base > 0.0f)) {
    return invalid(kName, "eps and base must be positive");
  }
  switch (backend.device()) {
  case Device::kHost:
    return host::qsa_write_keys(cache, keys, slots, positions, norm, eps, ratio, rotary_dim, base);
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::qsa_write_keys(static_cast<CudaBackend&>(backend), cache, keys, slots, positions,
                                norm, eps, ratio, rotary_dim, base);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

std::int64_t qsa_selection_width(std::int64_t top_k, int ratio) {
  return top_k / ratio * ratio + ratio - 1;
}

std::int64_t qsa_select_workspace_bytes(std::int64_t n, std::int64_t capacity, int ratio) {
  const std::int64_t row_words =
      capacity / ratio + kQsaSelectHistogramWords + 2 * qsa_select_chunks(capacity, ratio);
  return n * row_words * static_cast<std::int64_t>(sizeof(float));
}

Status qsa_select(Backend& backend, const TensorView& selected, const TensorView& counts,
                  const TensorView& q, const TensorView& cache, const TensorView& slots,
                  const TensorView& positions, int ratio, std::int64_t top_k, float weight,
                  const TensorView& workspace) {
  constexpr const char* kName = "qsa_select";
  COOKILLM_RETURN_IF_ERROR(check_cache(backend, cache, kName));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, q, kName, "q", DType::kF32, 3));
  const std::int64_t n = q.shape()[0];
  if (q.shape()[2] != kQsaIndexerDim || qsa_key_size(cache) != kQsaIndexerDim) {
    return invalid(kName, "q " + q.shape().to_string() + " and cache " + cache.shape().to_string() +
                              " must hold keys of " + std::to_string(kQsaIndexerDim));
  }
  COOKILLM_RETURN_IF_ERROR(check_rows(backend, slots, positions, n, kName));
  COOKILLM_RETURN_IF_ERROR(check_ratio(ratio, kName));
  if (top_k < ratio) {
    return invalid(kName, "top_k " + std::to_string(top_k) + " holds no block of " +
                              std::to_string(ratio));
  }
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, selected, kName, "selected", DType::kI32, 2));
  COOKILLM_RETURN_IF_ERROR(
      check_shape(selected, Dims({n, qsa_selection_width(top_k, ratio)}), kName, "selected"));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, counts, kName, "counts", DType::kI32, 1));
  COOKILLM_RETURN_IF_ERROR(check_shape(counts, Dims({n}), kName, "counts"));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, workspace, kName, "workspace", DType::kU8, 1));
  const std::int64_t needed = qsa_select_workspace_bytes(n, cache.shape()[1], ratio);
  if (workspace.shape()[0] < needed ||
      reinterpret_cast<std::uintptr_t>(workspace.data()) % alignof(float) != 0) {
    return invalid(kName, "workspace needs " + std::to_string(needed) +
                              " bytes, 4-byte aligned; it has " +
                              std::to_string(workspace.shape()[0]));
  }
  switch (backend.device()) {
  case Device::kHost:
    return host::qsa_select(selected, counts, q, cache, slots, positions, ratio, top_k, weight);
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::qsa_select(static_cast<CudaBackend&>(backend), selected, counts, q, cache, slots,
                            positions, ratio, top_k, weight, workspace);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

} // namespace cookillm
