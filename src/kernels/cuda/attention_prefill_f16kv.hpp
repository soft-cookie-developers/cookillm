#pragma once

// CUDA implementation of kernels/attention_prefill_f16kv.hpp. Arguments are already checked by
// kernels/attention_prefill_f16kv.cpp.

#include "core/cuda_backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm::cuda {

bool attention_prefill_supported(int compute_capability, std::int64_t heads, std::int64_t kv_heads,
                                 std::int64_t dim);

std::int64_t attention_prefill_workspace_bytes(std::int64_t n, std::int64_t width,
                                               std::int64_t capacity);

Status attention_prefill_f16kv(CudaBackend& backend, const TensorView& out, const TensorView& q,
                               const TensorView& k_cache, const TensorView& v_cache,
                               const TensorView& slots, const TensorView& selected,
                               const TensorView& counts, float scale, const TensorView& workspace);

Status attention_prefill_q4kv(CudaBackend& backend, const TensorView& out, const TensorView& q,
                              const TensorView& k_cache, const TensorView& v_cache,
                              const TensorView& slots, const TensorView& selected,
                              const TensorView& counts, float scale, const TensorView& workspace);

} // namespace cookillm::cuda
