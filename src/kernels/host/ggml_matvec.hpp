#pragma once

// Host implementation of quantize_q8_1 and the products of kernels/ggml_matvec.hpp. Arguments are
// already checked by kernels/ggml_matvec.cpp.

#include "core/ggml_type.hpp"
#include "core/tensor_view.hpp"

namespace cookillm::host {

void quantize_q8_1(const TensorView& out, const TensorView& in);

// quantize_q8_1 into q8 (U8 [rows, cols / 32 * 36]) of the contiguous F32 values of `values`, read
// as [rows, cols] whatever their shape. Does nothing for an empty q8.
void quantize_q8_1_output(const TensorView& q8, const TensorView& values);

void ggml_matvec(const TensorView& out, const TensorView& weights, GgmlType type,
                 const TensorView& in);

void ggml_matvec_experts(const TensorView& out, const TensorView& weights, GgmlType type,
                         const TensorView& in, const TensorView& ids);

void ggml_matvec_glu(const TensorView& out, const TensorView& gate, const TensorView& up,
                     GgmlType type, const TensorView& in);

void ggml_matvec_experts_glu(const TensorView& out, const TensorView& gate, const TensorView& up,
                             GgmlType type, const TensorView& in, const TensorView& ids);

} // namespace cookillm::host
