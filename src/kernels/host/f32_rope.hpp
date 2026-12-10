#pragma once

// Host implementation of rope_neox_f32. Arguments are already checked by kernels/f32_rope.cpp.

#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm::host {

void rope_neox_f32(const TensorView& x, const TensorView& positions, std::int64_t rotary_dim,
                   float base);

} // namespace cookillm::host
