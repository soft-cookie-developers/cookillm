#pragma once

// Host implementations of the q4_0 cache steps. Arguments are already checked by
// kernels/kv_q4_0.cpp.

#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm::host {

Status write_kv_q4_0(const TensorView& k_cache, const TensorView& v_cache, const TensorView& k,
                     const TensorView& v, const TensorView& slots, const TensorView& positions);

void rotate_heads_f32(const TensorView& x, std::int64_t block);

Status attention_decode_q4kv(const TensorView& out, const TensorView& q, const TensorView& k_cache,
                             const TensorView& v_cache, const TensorView& slots,
                             const TensorView& positions, float scale, const TensorView& selected,
                             const TensorView& counts);

} // namespace cookillm::host
