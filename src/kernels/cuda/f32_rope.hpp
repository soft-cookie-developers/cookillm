#pragma once

// CUDA implementation of rope_neox_f32. Arguments are already checked by kernels/f32_rope.cpp.

#include "core/cuda_backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm::cuda {

Status rope_neox_f32(CudaBackend& backend, const TensorView& x, const TensorView& positions,
                     std::int64_t rotary_dim, float base);

} // namespace cookillm::cuda
