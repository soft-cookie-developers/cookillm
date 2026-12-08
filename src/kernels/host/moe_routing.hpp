#pragma once

// Host implementations of moe_route and moe_combine. Arguments are already checked by
// kernels/moe_routing.cpp.

#include "core/tensor_view.hpp"

namespace cookillm::host {

void moe_route(const TensorView& ids, const TensorView& weights, const TensorView& logits);

void moe_combine(const TensorView& out, const TensorView& experts, const TensorView& weights,
                 const TensorView& shared, const TensorView& shared_logit);

} // namespace cookillm::host
