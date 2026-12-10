#pragma once

// Host implementations of rms_norm, add_rms_norm and rms_norm_gated. Arguments are already checked
// by kernels/norm.cpp.

#include "core/tensor_view.hpp"

namespace cookillm::host {

void rms_norm(const TensorView& out, const TensorView& in, const TensorView& weight, float eps);

void add_rms_norm(const TensorView& out, const TensorView& residual, const TensorView& in,
                  const TensorView& weight, float eps);

void rms_norm_gated(const TensorView& out, const TensorView& in, const TensorView& gate,
                    const TensorView& weight, float eps);

} // namespace cookillm::host
