#pragma once

// The RMSNorm of float32 heads followed by their NeoX rotation, in one pass: the same values as
// rms_norm_f32 and then rope_neox_f32, bit for bit, from one launch instead of two.

#include "core/backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm {

//   out        F32 [n, heads, head_dim], contiguous
//   in         F32 [n, heads, head_dim]; only the values of a head need be adjacent, so it may be
//              some heads of a wider projection
//   weight     F32 [1 or heads, head_dim], shared by the heads or one row per head
//   positions  I32 [n]
//
// rotary_dim is even and at most head_dim; values past it are normed and not rotated.
Status rms_norm_rope_f32(Backend& backend, const TensorView& out, const TensorView& in,
                         const TensorView& weight, float eps, const TensorView& positions,
                         std::int64_t rotary_dim, float base);

} // namespace cookillm
