#pragma once

// CUDA implementation of rms_norm_rope_f32. Arguments are already checked by
// kernels/f32_norm_rope.cpp.

#include "core/cuda_backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm::cuda {

Status rms_norm_rope_f32(CudaBackend& backend, const TensorView& out, const TensorView& in,
                         const TensorView& weight, float eps, const TensorView& positions,
                         std::int64_t rotary_dim, float base);

} // namespace cookillm::cuda
