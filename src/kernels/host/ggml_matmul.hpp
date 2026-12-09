#pragma once

// Host implementation of the products of kernels/ggml_matmul.hpp: ggml_matvec's products on the
// q8_1 form of the activations. Arguments are already checked by kernels/ggml_matmul.cpp.

#include "core/ggml_type.hpp"
#include "core/tensor_view.hpp"

namespace cookillm::host {

void ggml_matmul(const TensorView& out, const TensorView& weights, GgmlType type,
                 const TensorView& in);

void ggml_matmul_glu(const TensorView& out, const TensorView& gate, const TensorView& up,
                     GgmlType type, const TensorView& in);

void ggml_matmul_experts(const TensorView& out, const TensorView& weights, GgmlType type,
                         const TensorView& in, const TensorView& ids);

void ggml_matmul_experts_glu(const TensorView& out, const TensorView& gate, const TensorView& up,
                             GgmlType type, const TensorView& in, const TensorView& ids);

} // namespace cookillm::host
