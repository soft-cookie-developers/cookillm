#pragma once

// Host implementation of apply_rope. Arguments are already checked by kernels/rope.cpp.

#include "core/tensor_view.hpp"
#include "kernels/rope.hpp"

namespace cookillm::host {

void apply_rope(const TensorView& x, const TensorView& positions, const RopeTable& table);

} // namespace cookillm::host
