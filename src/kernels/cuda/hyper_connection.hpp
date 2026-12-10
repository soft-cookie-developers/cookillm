#pragma once

// CUDA implementations of the hyper-connection steps. Arguments are already checked by
// kernels/hyper_connection.cpp.

#include "core/cuda_backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

namespace cookillm::cuda {

Status hc_expand(CudaBackend& backend, const TensorView& res, const TensorView& x);
Status hc_pair(CudaBackend& backend, const TensorView& out, const TensorView& shared,
               const TensorView& streams);

Status hc_low_rank(CudaBackend& backend, const TensorView& lo, const TensorView& inject,
                   const TensorView& proj, int hc, const TensorView& lo_q8);

Status hc_mix(CudaBackend& backend, const TensorView& out, const TensorView& xn,
              const TensorView& gate, const TensorView& q8);

Status hc_combine(CudaBackend& backend, const TensorView& res, const TensorView& block,
                  const TensorView& inject);
Status hc_combine_norm(CudaBackend& backend, const TensorView& res, const TensorView& block,
                       const TensorView& inject, const TensorView& xn, const TensorView& weight,
                       float eps, const TensorView& xn_q8);

} // namespace cookillm::cuda
