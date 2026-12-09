#pragma once

// Host implementation of f32_matmul. Arguments are already checked by kernels/f32_matmul.cpp.

#include "core/tensor_view.hpp"

namespace cookillm::host {

void f32_matmul(const TensorView& out, const TensorView& in, const TensorView& weight);

} // namespace cookillm::host
