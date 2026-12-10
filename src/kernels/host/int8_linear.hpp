#pragma once

// Host implementation of int8_linear. Arguments are already checked by kernels/int8_linear.cpp.
// Single-threaded: a reference for tests and small inputs.

#include "core/tensor_view.hpp"
#include "kernels/int8_linear.hpp"

namespace cookillm::host {

void int8_linear(const TensorView& out, const TensorView& in, const Int8Linear& weights);

} // namespace cookillm::host
