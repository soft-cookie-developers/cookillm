#pragma once

// CUDA implementation of kernels/attention_prefill_ggml.hpp, through llama.cpp's flash-attention
// kernels in third_party/ggml. Arguments are already checked by kernels/attention_prefill_ggml.cpp.

#include "core/cuda_backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm::cuda {

bool attention_prefill_ggml_supported(std::int64_t heads, std::int64_t kv_heads, std::int64_t dim);

std::int64_t attention_prefill_ggml_workspace_bytes(const CudaBackend& backend, std::int64_t n,
                                                    std::int64_t dim, std::int64_t cells,
                                                    std::int64_t selection_max);

Status attention_prefill_ggml(CudaBackend& backend, const TensorView& out, const TensorView& q,
                              const TensorView& k, const TensorView& v, std::int64_t cells,
                              const TensorView& selected, const TensorView& counts, float scale,
                              std::int64_t selection_max, const TensorView& workspace);

} // namespace cookillm::cuda
