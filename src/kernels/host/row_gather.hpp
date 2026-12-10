#pragma once

// Host implementation of gather_rows_f32. Arguments are already checked by kernels/row_gather.cpp.

#include "core/tensor_view.hpp"

namespace cookillm::host {

void gather_rows_f32(const TensorView& out, const TensorView& in, const TensorView& rows);

} // namespace cookillm::host
