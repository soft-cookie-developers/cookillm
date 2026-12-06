#pragma once

// CUDA implementations of write_kv_cache and paged_attention_decode. Arguments are already
// checked by kernels/attention.cpp.

#include "core/cuda_backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

namespace cookillm::cuda {

Status write_kv_cache(CudaBackend& backend, const TensorView& k_cache, const TensorView& v_cache,
                      const TensorView& k, const TensorView& v, const TensorView& slots);

Status paged_attention_decode(CudaBackend& backend, const TensorView& out, const TensorView& q,
                              const TensorView& k_cache, const TensorView& v_cache,
                              const TensorView& block_tables, const TensorView& context_lens,
                              float scale);

} // namespace cookillm::cuda
