#include "kernels/attention_prefill_f16kv.hpp"

#include "cookillm/config.hpp"
#include "kernels/checks.hpp"
#include "kernels/q4_0.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#include "kernels/cuda/attention_prefill_f16kv.hpp"
#endif

#include <cstdint>
#include <string>

namespace cookillm {

using kernel_checks::check_shape;
using kernel_checks::check_tensor;
using kernel_checks::invalid;
using kernel_checks::unsupported;

namespace {

// The merged lists pack a cell's index below a tile's token bits.
constexpr std::int64_t kMaxCapacity = std::int64_t{1} << 24;

} // namespace

bool attention_prefill_supported(const Backend& backend, std::int64_t heads, std::int64_t kv_heads,
                                 std::int64_t dim) {
#if COOKILLM_WITH_CUDA
  if (backend.device() == Device::kCuda) {
    return cuda::attention_prefill_supported(
        static_cast<const CudaBackend&>(backend).properties().compute_capability, heads, kv_heads,
        dim);
  }
#else
  (void)heads;
  (void)kv_heads;
  (void)dim;
#endif
  (void)backend;
  return false;
}

std::int64_t attention_prefill_workspace_bytes(const Backend& backend, std::int64_t n,
                                               std::int64_t width, std::int64_t capacity) {
#if COOKILLM_WITH_CUDA
  if (backend.device() == Device::kCuda) {
    return cuda::attention_prefill_workspace_bytes(n, width, capacity);
  }
#else
  (void)n;
  (void)width;
  (void)capacity;
#endif
  (void)backend;
  return 0;
}

namespace {

// The checks both cache formats share; the caches' own type and shape are checked by the caller.
Status check_prefill(Backend& backend, const TensorView& out, const TensorView& q,
                     const TensorView& k_cache, const TensorView& v_cache, const TensorView& slots,
                     const TensorView& selected, const TensorView& counts,
                     const TensorView& workspace, const char* kName) {
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, out, kName, "out", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, q, kName, "q", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, slots, kName, "slots", DType::kI32, 1));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, selected, kName, "selected", DType::kI32, 2));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, counts, kName, "counts", DType::kI32, 1));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, workspace, kName, "workspace", DType::kU8, 1));
  const std::int64_t n = q.shape()[0];
  const std::int64_t heads = q.shape()[1];
  const std::int64_t dim = q.shape()[2];
  const std::int64_t capacity = k_cache.shape()[1];
  const std::int64_t kv_heads = k_cache.shape()[2];
  if (n < 1) {
    return invalid(kName, "the run has no tokens");
  }
  if (!attention_prefill_supported(backend, heads, kv_heads, dim)) {
    return invalid(kName, std::to_string(heads) + " heads over " + std::to_string(kv_heads) +
                              " key and value heads of " + std::to_string(dim) +
                              " values do not run on this device");
  }
  if (capacity > kMaxCapacity) {
    return invalid(kName, "a cache of " + std::to_string(capacity) + " cells is longer than the " +
                              std::to_string(kMaxCapacity) + " the kernel indexes");
  }
  COOKILLM_RETURN_IF_ERROR(check_shape(out, Dims({n, heads, dim}), kName, "out"));
  COOKILLM_RETURN_IF_ERROR(check_shape(v_cache, k_cache.shape(), kName, "v_cache"));
  COOKILLM_RETURN_IF_ERROR(check_shape(slots, Dims({n}), kName, "slots"));
  COOKILLM_RETURN_IF_ERROR(check_shape(counts, Dims({n}), kName, "counts"));
  if (selected.shape()[0] != n || selected.shape()[1] < 1) {
    return invalid(kName, "selected must hold a list of at least one cell for each of the " +
                              std::to_string(n) + " tokens");
  }
  const std::int64_t needed =
      attention_prefill_workspace_bytes(backend, n, selected.shape()[1], capacity);
  if (workspace.shape()[0] < needed) {
    return invalid(kName, "workspace holds " + std::to_string(workspace.shape()[0]) + " bytes, " +
                              std::to_string(needed) + " are needed");
  }
  return Status::ok();
}

} // namespace

Status attention_prefill_f16kv(Backend& backend, const TensorView& out, const TensorView& q,
                               const TensorView& k_cache, const TensorView& v_cache,
                               const TensorView& slots, const TensorView& selected,
                               const TensorView& counts, float scale, const TensorView& workspace) {
  constexpr const char* kName = "attention_prefill_f16kv";
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, k_cache, kName, "k_cache", DType::kF16, 4));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, v_cache, kName, "v_cache", DType::kF16, 4));
  COOKILLM_RETURN_IF_ERROR(
      check_prefill(backend, out, q, k_cache, v_cache, slots, selected, counts, workspace, kName));
  COOKILLM_RETURN_IF_ERROR(check_shape(
      k_cache, Dims({k_cache.shape()[0], k_cache.shape()[1], k_cache.shape()[2], q.shape()[2]}),
      kName, "k_cache"));
#if COOKILLM_WITH_CUDA
  return cuda::attention_prefill_f16kv(static_cast<CudaBackend&>(backend), out, q, k_cache, v_cache,
                                       slots, selected, counts, scale, workspace);
#else
  (void)scale;
  return unsupported(kName, backend);
#endif
}

Status attention_prefill_q4kv(Backend& backend, const TensorView& out, const TensorView& q,
                              const TensorView& k_cache, const TensorView& v_cache,
                              const TensorView& slots, const TensorView& selected,
                              const TensorView& counts, float scale, const TensorView& workspace) {
  constexpr const char* kName = "attention_prefill_q4kv";
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, k_cache, kName, "k_cache", DType::kU8, 4));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, v_cache, kName, "v_cache", DType::kU8, 4));
  COOKILLM_RETURN_IF_ERROR(
      check_prefill(backend, out, q, k_cache, v_cache, slots, selected, counts, workspace, kName));
  COOKILLM_RETURN_IF_ERROR(check_shape(
      k_cache,
      Dims({k_cache.shape()[0], k_cache.shape()[1], k_cache.shape()[2], q4_0_bytes(q.shape()[2])}),
      kName, "k_cache"));
#if COOKILLM_WITH_CUDA
  return cuda::attention_prefill_q4kv(static_cast<CudaBackend&>(backend), out, q, k_cache, v_cache,
                                      slots, selected, counts, scale, workspace);
#else
  (void)scale;
  return unsupported(kName, backend);
#endif
}

} // namespace cookillm
