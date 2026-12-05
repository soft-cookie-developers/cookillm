#pragma once

// Host implementation of int4_linear, on the checkpoint layout. Arguments are already checked by
// kernels/linear.cpp. Single-threaded and slow: a reference for tests and small inputs.

#include "core/tensor_view.hpp"
#include "kernels/linear.hpp"

namespace cookillm::host {

void int4_linear(const TensorView& out, const TensorView& in, const Int4Linear& weights);

} // namespace cookillm::host
