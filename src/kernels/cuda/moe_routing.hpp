#pragma once

// CUDA implementations of moe_route and moe_combine. Arguments are already checked by
// kernels/moe_routing.cpp.

#include "core/cuda_backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

namespace cookillm::cuda {

Status moe_route(CudaBackend& backend, const TensorView& ids, const TensorView& weights,
                 const TensorView& logits);

Status moe_combine(CudaBackend& backend, const TensorView& out, const TensorView& experts,
                   const TensorView& weights, const TensorView& shared,
                   const TensorView& shared_logit);

} // namespace cookillm::cuda
