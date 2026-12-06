#pragma once

// Host implementation of embed_int8. Arguments are already checked by kernels/embedding.cpp.

#include "core/tensor_view.hpp"

namespace cookillm::host {

void embed_int8(const TensorView& out, const TensorView& ids, const TensorView& table,
                const TensorView& scales, int group_size);

} // namespace cookillm::host
