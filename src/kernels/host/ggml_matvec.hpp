#pragma once

// Host implementation of quantize_q8_1, ggml_matvec and ggml_matvec_experts. Arguments are already
// checked by kernels/ggml_matvec.cpp.

#include "core/ggml_type.hpp"
#include "core/tensor_view.hpp"

namespace cookillm::host {

void quantize_q8_1(const TensorView& out, const TensorView& in);

void ggml_matvec(const TensorView& out, const TensorView& weights, GgmlType type,
                 const TensorView& in);

void ggml_matvec_experts(const TensorView& out, const TensorView& weights, GgmlType type,
                         const TensorView& in, const TensorView& ids);

} // namespace cookillm::host
