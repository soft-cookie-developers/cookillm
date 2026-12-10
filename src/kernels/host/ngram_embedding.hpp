#pragma once

// Host implementations of the n-gram embedding steps. Arguments are already checked by
// kernels/ngram_embedding.cpp; slot values are checked here, on the host.

#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm::host {

void ngram_gate(const TensorView& gated, const TensorView& key, const TensorView& query,
                const TensorView& value);

Status ngram_conv_add(const TensorView& streams, const TensorView& gated, const TensorView& in,
                      const TensorView& state, const TensorView& weight, std::int64_t dilation,
                      const TensorView& slots, const TensorView& after);

} // namespace cookillm::host
