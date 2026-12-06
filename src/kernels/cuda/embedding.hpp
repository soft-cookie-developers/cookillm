#pragma once

// CUDA implementation of embed_int8. Arguments are already checked by kernels/embedding.cpp.

#include "core/cuda_backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

namespace cookillm::cuda {

Status embed_int8(CudaBackend& backend, const TensorView& out, const TensorView& ids,
                  const TensorView& table, const TensorView& scales, int group_size);

} // namespace cookillm::cuda
