#pragma once

// Host implementations of the f16-cache attention steps. Arguments are already checked by
// kernels/attention_f16kv.cpp; slots and positions are checked here, on the host.

#include "core/status.hpp"
#include "core/tensor_view.hpp"

namespace cookillm::host {

Status write_kv_f16(const TensorView& k_cache, const TensorView& v_cache, const TensorView& k,
                    const TensorView& v, const TensorView& slots, const TensorView& positions);

Status attention_decode_f16kv(const TensorView& out, const TensorView& q, const TensorView& k_cache,
                              const TensorView& v_cache, const TensorView& slots,
                              const TensorView& positions, float scale, const TensorView& selected,
                              const TensorView& counts);

} // namespace cookillm::host
