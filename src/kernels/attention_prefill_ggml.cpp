#include "kernels/attention_prefill_ggml.hpp"

#include "cookillm/config.hpp"
#include "kernels/checks.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#include "kernels/cuda/attention_prefill_ggml.hpp"
#endif

#include <algorithm>
#include <cstdint>
#include <string>

namespace cookillm {

using kernel_checks::check_shape;
using kernel_checks::check_tensor;
using kernel_checks::invalid;
using kernel_checks::unsupported;

namespace {

// llama_kv_cache::get_n_kv pads the cells it attends to to this many.
constexpr std::int64_t kCellPadding = 256;
// llama.cpp's block list holds a multiple of this many blocks, more than the complete blocks and
// at least this many (kpool_pad in llama-memory-hybrid-idx.cpp).
constexpr std::int64_t kBlockListPadding = 64;

std::int64_t round_up(std::int64_t value, std::int64_t multiple) {
  return (value + multiple - 1) / multiple * multiple;
}

} // namespace

std::int64_t attention_prefill_ggml_cells(std::int64_t end, std::int64_t capacity) {
  return std::min(capacity, std::max(kCellPadding, round_up(end, kCellPadding)));
}

std::int64_t attention_prefill_ggml_selection_max(std::int64_t end, std::int64_t top_k, int ratio) {
  const std::int64_t blocks = end / ratio;
  const std::int64_t listed = std::max(kBlockListPadding, round_up(blocks + 1, kBlockListPadding));
  return ratio * std::min(listed, top_k / ratio) + ratio - 1;
}

bool attention_prefill_ggml_supported(Backend& backend, std::int64_t heads, std::int64_t kv_heads,
                                      std::int64_t dim) {
#if COOKILLM_WITH_CUDA
  if (backend.device() == Device::kCuda) {
    return cuda::attention_prefill_ggml_supported(heads, kv_heads, dim);
  }
#else
  (void)heads;
  (void)kv_heads;
  (void)dim;
#endif
  (void)backend;
  return false;
}

std::int64_t attention_prefill_ggml_workspace_bytes(Backend& backend, std::int64_t n,
                                                    std::int64_t heads, std::int64_t kv_heads,
                                                    std::int64_t dim, std::int64_t cells,
                                                    std::int64_t selection_max) {
  (void)heads;
  (void)kv_heads;
#if COOKILLM_WITH_CUDA
  if (backend.device() == Device::kCuda) {
    return cuda::attention_prefill_ggml_workspace_bytes(static_cast<const CudaBackend&>(backend), n,
                                                        dim, cells, selection_max);
  }
#else
  (void)n;
  (void)dim;
  (void)cells;
  (void)selection_max;
#endif
  (void)backend;
  return 0;
}

Status attention_prefill_ggml(Backend& backend, const TensorView& out, const TensorView& q,
                              const TensorView& k, const TensorView& v, std::int64_t cells,
                              const TensorView& selected, const TensorView& counts, float scale,
                              std::int64_t selection_max, const TensorView& workspace) {
  constexpr const char* kName = "attention_prefill_ggml";
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, out, kName, "out", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, q, kName, "q", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, k, kName, "k", DType::kF16, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, v, kName, "v", DType::kF16, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, selected, kName, "selected", DType::kI32, 2));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, counts, kName, "counts", DType::kI32, 1));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, workspace, kName, "workspace", DType::kU8, 1));
  const std::int64_t n = q.shape()[0];
  const std::int64_t heads = q.shape()[1];
  const std::int64_t dim = q.shape()[2];
  const std::int64_t capacity = k.shape()[0];
  const std::int64_t kv_heads = k.shape()[1];
  if (n < kAttentionPrefillGgmlMinTokens) {
    return invalid(kName, std::to_string(n) + " tokens are fewer than the " +
                              std::to_string(kAttentionPrefillGgmlMinTokens) + " the kernel takes");
  }
  if (!attention_prefill_ggml_supported(backend, heads, kv_heads, dim)) {
    return invalid(kName, std::to_string(heads) + " heads over " + std::to_string(kv_heads) +
                              " key and value heads of " + std::to_string(dim) +
                              " values do not run on this device");
  }
  COOKILLM_RETURN_IF_ERROR(check_shape(out, Dims({n, heads, dim}), kName, "out"));
  COOKILLM_RETURN_IF_ERROR(check_shape(k, Dims({capacity, kv_heads, dim}), kName, "k"));
  COOKILLM_RETURN_IF_ERROR(check_shape(v, Dims({capacity, kv_heads, dim}), kName, "v"));
  if (selected.shape()[0] != n) {
    return invalid(kName, "selected has " + std::to_string(selected.shape()[0]) + " rows for " +
                              std::to_string(n) + " tokens");
  }
  COOKILLM_RETURN_IF_ERROR(check_shape(counts, Dims({n}), kName, "counts"));
  if (cells < 1 || cells > capacity) {
    return invalid(kName, std::to_string(cells) + " cells do not fit a cache of " +
                              std::to_string(capacity));
  }
  if (selection_max < 1) {
    return invalid(kName, "selection_max must be positive");
  }
  const std::int64_t needed = attention_prefill_ggml_workspace_bytes(backend, n, heads, kv_heads,
                                                                     dim, cells, selection_max);
  if (workspace.shape()[0] < needed) {
    return invalid(kName, "workspace holds " + std::to_string(workspace.shape()[0]) + " bytes, " +
                              std::to_string(needed) + " are needed");
  }
#if COOKILLM_WITH_CUDA
  return cuda::attention_prefill_ggml(static_cast<CudaBackend&>(backend), out, q, k, v, cells,
                                      selected, counts, scale, selection_max, workspace);
#else
  (void)scale;
  return unsupported(kName, backend);
#endif
}

} // namespace cookillm
