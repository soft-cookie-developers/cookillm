#pragma once

// Host implementation of int4_linear. Arguments are already checked by kernels/linear.cpp.
// Single-threaded and slow: a reference for tests and small inputs.

#include "core/tensor_view.hpp"
#include "kernels/linear.hpp"

namespace cookillm::host {

// Writes the weights Marlin multiplies with, bf16(q * bf16(scale)), into `out` (BF16 [out, in])
// from the checkpoint layout: `packed` I32 [out, in / 8] and `scales` F16 [out, in / group_size].
void dequantize_int4_linear(const TensorView& out, const TensorView& packed,
                            const TensorView& scales, int group_size);

// On either host layout: packed, unpacking each output feature's weights per call, or
// dequantized by dequantize_int4_linear. Both give the same bits.
void int4_linear(const TensorView& out, const TensorView& in, const Int4Linear& weights);

} // namespace cookillm::host
