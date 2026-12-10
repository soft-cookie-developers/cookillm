#pragma once

// CUDA implementations of the n-gram embedding steps. Arguments are already checked by
// kernels/ngram_embedding.cpp. A slot outside the state leaves that row and every state as
// they were.

#include "core/cuda_backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm::cuda {

Status ngram_gate(CudaBackend& backend, const TensorView& gated, const TensorView& key,
                  const TensorView& query, const TensorView& value);

Status ngram_conv_add(CudaBackend& backend, const TensorView& streams, const TensorView& gated,
                      const TensorView& in, const TensorView& state, const TensorView& weight,
                      std::int64_t dilation, const TensorView& slots, const TensorView& after);

} // namespace cookillm::cuda
