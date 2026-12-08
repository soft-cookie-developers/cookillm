#pragma once

// Rotary position embedding on float32 heads, in the NeoX pairing ggml uses for its multi-section
// rope: pair i rotates element i with element i + rotary_dim / 2, by the angle
//
//   position * theta_scale^i,  theta_scale = base^(-2 / rotary_dim)
//
// Elements past rotary_dim pass through. For text every position axis of a multi-section rope
// holds the same position, so the sections drop out and this is the whole rotation.

#include "core/backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm {

//   x          F32 [n, heads, head_dim], contiguous; rotated in place
//   positions  I32 [n]
//
// rotary_dim is even and at most head_dim.
Status rope_neox_f32(Backend& backend, const TensorView& x, const TensorView& positions,
                     std::int64_t rotary_dim, float base);

} // namespace cookillm
