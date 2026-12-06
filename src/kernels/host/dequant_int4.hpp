#pragma once

// Host implementation of dequantize_int4. Arguments are already checked by kernels/dequant.cpp.

#include "core/tensor_view.hpp"

namespace cookillm::host {

void dequantize_int4(const TensorView& out, const TensorView& packed, const TensorView& scales,
                     int group_size);

} // namespace cookillm::host
