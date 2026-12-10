#pragma once

// Host implementation of f32_linear. Arguments are already checked by kernels/f32_linear.cpp.

#include "core/tensor_view.hpp"

namespace cookillm::host {

void f32_linear(const TensorView& out, const TensorView& in, const TensorView& weight);

} // namespace cookillm::host
