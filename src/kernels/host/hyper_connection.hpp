#pragma once

// Host implementations of the hyper-connection steps. Arguments are already checked by
// kernels/hyper_connection.cpp.

#include "core/tensor_view.hpp"

namespace cookillm::host {

void hc_expand(const TensorView& res, const TensorView& x);
void hc_pair(const TensorView& out, const TensorView& shared, const TensorView& streams);

void hc_low_rank(const TensorView& lo, const TensorView& inject, const TensorView& proj, int hc);

void hc_mix(const TensorView& out, const TensorView& xn, const TensorView& gate);

void hc_combine(const TensorView& res, const TensorView& block, const TensorView& inject);

} // namespace cookillm::host
