#pragma once

// Host implementation of dequantize_ggml. Arguments are already checked by kernels/dequant.cpp.

#include "core/ggml_type.hpp"
#include "core/tensor_view.hpp"

namespace cookillm::host {

void dequantize_ggml(const TensorView& out, const TensorView& blocks, GgmlType type);

} // namespace cookillm::host
