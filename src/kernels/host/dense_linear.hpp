#pragma once

// Host implementation of bf16_linear. Arguments are already checked by kernels/dense_linear.cpp.

#include "core/tensor_view.hpp"

namespace cookillm::host {

void bf16_linear(const TensorView& out, const TensorView& in, const TensorView& weight);

} // namespace cookillm::host
