#pragma once

// Host implementations of the float32 RMSNorms. Arguments are already checked by
// kernels/f32_norm.cpp.

#include "core/tensor_view.hpp"

namespace cookillm::host {

void rms_norm_f32(const TensorView& out, const TensorView& in, const TensorView& weight, float eps);

void rms_norm_sigmoid_gated_f32(const TensorView& out, const TensorView& in, const TensorView& gate,
                                const TensorView& weight, float eps);

} // namespace cookillm::host
