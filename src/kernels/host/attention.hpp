#pragma once

// Host implementations of write_kv_cache and paged_attention_decode. Arguments are already
// checked by kernels/attention.cpp; the host also checks the slot, block and length values, which
// it can see.

#include "core/status.hpp"
#include "core/tensor_view.hpp"

namespace cookillm::host {

Status write_kv_cache(const TensorView& k_cache, const TensorView& v_cache, const TensorView& k,
                      const TensorView& v, const TensorView& slots);

Status paged_attention_decode(const TensorView& out, const TensorView& q, const TensorView& k_cache,
                              const TensorView& v_cache, const TensorView& block_tables,
                              const TensorView& context_lens, float scale);

} // namespace cookillm::host
