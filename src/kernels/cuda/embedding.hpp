#pragma once

// CUDA implementations of embed_int8 and embed_bf16_f32. Arguments are already checked by
// kernels/embedding.cpp.

#include "core/cuda_backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

namespace cookillm::cuda {

Status embed_int8(CudaBackend& backend, const TensorView& out, const TensorView& ids,
                  const TensorView& table, const TensorView& scales, int group_size);

Status embed_bf16_f32(CudaBackend& backend, const TensorView& out, const TensorView& ids,
                      const TensorView& table);

} // namespace cookillm::cuda
