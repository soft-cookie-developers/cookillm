#pragma once

// Host implementations of silu_mul and add. Arguments are already checked by
// kernels/elementwise.cpp.

#include "core/tensor_view.hpp"

namespace cookillm::host {

void silu_mul(const TensorView& out, const TensorView& gate, const TensorView& up);

void add(const TensorView& out, const TensorView& a, const TensorView& b);

} // namespace cookillm::host
