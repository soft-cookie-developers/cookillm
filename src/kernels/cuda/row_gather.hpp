#pragma once

// CUDA implementation of gather_rows_f32. Arguments are already checked by kernels/row_gather.cpp.

#include "core/cuda_backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

namespace cookillm::cuda {

Status gather_rows_f32(CudaBackend& backend, const TensorView& out, const TensorView& in,
                       const TensorView& rows);

} // namespace cookillm::cuda
