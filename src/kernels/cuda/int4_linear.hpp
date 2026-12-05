#pragma once

// CUDA implementation of int4_linear on Marlin. Arguments are already checked by
// kernels/linear.cpp.

#include "core/cuda_backend.hpp"
#include "core/device_arena.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"
#include "kernels/linear.hpp"

namespace cookillm::cuda {

// Transposes the checkpoint weights to GPTQ layout in temporary memory, repacks them for Marlin,
// and converts the F16 scales to bf16 in Marlin's order.
Result<Int4Linear> prepare_int4_linear(CudaBackend& backend, DeviceArena& arena,
                                       const TensorView& packed, const TensorView& scales,
                                       int group_size);

Status int4_linear(CudaBackend& backend, const TensorView& out, const TensorView& in,
                   const Int4Linear& weights, DeviceArena& scratch);

} // namespace cookillm::cuda
