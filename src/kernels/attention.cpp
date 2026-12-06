#include "kernels/attention.hpp"

#include "cookillm/config.hpp"
#include "kernels/checks.hpp"
#include "kernels/host/attention.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#include "kernels/cuda/attention.hpp"
#endif

#include <cstdint>
#include <string>

namespace cookillm {

using kernel_checks::check_shape;
using kernel_checks::invalid;

namespace {

Status check_tensor(const Backend& backend, const TensorView& view, const char* kernel,
                    const char* name, DType dtype, int rank) {
  COOKILLM_RETURN_IF_ERROR(require_device(backend, view, name));
  if (view.dtype() != dtype) {
    return invalid(kernel, std::string(name) + " is " + std::string(dtype_name(view.dtype())) +
                               ", expected " + std::string(dtype_name(dtype)));
  }
  if (view.rank() != rank) {
    return invalid(kernel, std::string(name) + " has shape " + view.shape().to_string() +
                               ", expected rank " + std::to_string(rank));
  }
  if (!view.is_contiguous()) {
    return invalid(kernel, std::string(name) + " is not contiguous");
  }
  return Status::ok();
}

// k_cache and v_cache: BF16 [blocks, block_size, kv_heads, head_dim] of one shape.
Status check_cache(const Backend& backend, const TensorView& k_cache, const TensorView& v_cache,
                   const char* kernel) {
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, k_cache, kernel, "k_cache", DType::kBF16, 4));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, v_cache, kernel, "v_cache", DType::kBF16, 4));
  return check_shape(v_cache, k_cache.shape(), kernel, "v_cache");
}

Status unsupported(const char* kernel, const Backend& backend) {
  return invalid(kernel, "no implementation for " + std::string(device_name(backend.device())) +
                             " in this build");
}

} // namespace

Status write_kv_cache(Backend& backend, const TensorView& k_cache, const TensorView& v_cache,
                      const TensorView& k, const TensorView& v, const TensorView& slots) {
  constexpr const char* kName = "write_kv_cache";
  COOKILLM_RETURN_IF_ERROR(check_cache(backend, k_cache, v_cache, kName));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, slots, kName, "slots", DType::kI32, 1));
  const std::int64_t tokens = slots.shape()[0];
  const Dims token_shape({tokens, k_cache.shape()[2], k_cache.shape()[3]});
  for (const auto& [view, name] : {std::pair{&k, "k"}, std::pair{&v, "v"}}) {
    COOKILLM_RETURN_IF_ERROR(require_device(backend, *view, name));
    if (view->dtype() != DType::kBF16) {
      return invalid(kName, std::string(name) + " is " + std::string(dtype_name(view->dtype())) +
                                ", expected BF16");
    }
    COOKILLM_RETURN_IF_ERROR(check_shape(*view, token_shape, kName, name));
    if (view->strides()[2] != 1) {
      return invalid(kName, std::string(name) + " does not have adjacent values within a head");
    }
  }

  switch (backend.device()) {
  case Device::kHost:
    return host::write_kv_cache(k_cache, v_cache, k, v, slots);
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::write_kv_cache(static_cast<CudaBackend&>(backend), k_cache, v_cache, k, v, slots);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

Status paged_attention_decode(Backend& backend, const TensorView& out, const TensorView& q,
                              const TensorView& k_cache, const TensorView& v_cache,
                              const TensorView& block_tables, const TensorView& context_lens,
                              float scale) {
  constexpr const char* kName = "paged_attention_decode";
  COOKILLM_RETURN_IF_ERROR(check_cache(backend, k_cache, v_cache, kName));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, q, kName, "q", DType::kBF16, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, out, kName, "out", DType::kBF16, 3));
  COOKILLM_RETURN_IF_ERROR(
      check_tensor(backend, block_tables, kName, "block_tables", DType::kI32, 2));
  COOKILLM_RETURN_IF_ERROR(
      check_tensor(backend, context_lens, kName, "context_lens", DType::kI32, 1));
  const std::int64_t seqs = q.shape()[0];
  const std::int64_t heads = q.shape()[1];
  const std::int64_t kv_heads = k_cache.shape()[2];
  const std::int64_t head_dim = k_cache.shape()[3];
  COOKILLM_RETURN_IF_ERROR(check_shape(q, Dims({seqs, heads, head_dim}), kName, "q"));
  COOKILLM_RETURN_IF_ERROR(check_shape(out, q.shape(), kName, "out"));
  COOKILLM_RETURN_IF_ERROR(check_shape(context_lens, Dims({seqs}), kName, "context_lens"));
  if (block_tables.shape()[0] != seqs) {
    return invalid(kName, "block_tables has " + std::to_string(block_tables.shape()[0]) +
                              " rows for " + std::to_string(seqs) + " sequences");
  }
  if (kv_heads == 0 || heads % kv_heads != 0) {
    return invalid(kName, std::to_string(heads) + " query heads do not divide into " +
                              std::to_string(kv_heads) + " cache heads");
  }
  if (head_dim > kMaxAttentionHeadDim) {
    return invalid(kName, "head_dim " + std::to_string(head_dim) + " is above " +
                              std::to_string(kMaxAttentionHeadDim));
  }

  switch (backend.device()) {
  case Device::kHost:
    return host::paged_attention_decode(out, q, k_cache, v_cache, block_tables, context_lens,
                                        scale);
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::paged_attention_decode(static_cast<CudaBackend&>(backend), out, q, k_cache,
                                        v_cache, block_tables, context_lens, scale);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

} // namespace cookillm
