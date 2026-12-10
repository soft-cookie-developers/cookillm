#pragma once

// CUDA implementation of the QSA indexer. Arguments are already checked by
// kernels/qsa_indexer.cpp.

#include "core/cuda_backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm::cuda {

Status qsa_write_keys(CudaBackend& backend, const TensorView& cache, const TensorView& keys,
                      const TensorView& slots, const TensorView& positions, const TensorView& norm,
                      float eps, int ratio, std::int64_t rotary_dim, float base);

Status qsa_select(CudaBackend& backend, const TensorView& selected, const TensorView& counts,
                  const TensorView& q, const TensorView& cache, const TensorView& slots,
                  const TensorView& positions, int ratio, std::int64_t top_k, float weight,
                  const TensorView& workspace);

} // namespace cookillm::cuda
