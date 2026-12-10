#pragma once

// Host implementations of the float32 activations. Arguments are already checked by
// kernels/f32_activation.cpp.

#include "core/tensor_view.hpp"

namespace cookillm::host {

void swiglu_f32(const TensorView& out, const TensorView& gate, const TensorView& up);

void sigmoid_mul_f32(const TensorView& out, const TensorView& x, const TensorView& gate);

} // namespace cookillm::host
