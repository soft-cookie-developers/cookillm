#pragma once

// CUDA implementation of apply_rope. Arguments are already checked by kernels/rope.cpp.

#include "core/cuda_backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"
#include "kernels/rope.hpp"

namespace cookillm::cuda {

Status apply_rope(CudaBackend& backend, const TensorView& x, const TensorView& positions,
                  const RopeTable& table);

} // namespace cookillm::cuda
