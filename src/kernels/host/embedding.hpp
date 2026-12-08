#pragma once

// Host implementations of embed_int8 and embed_bf16_f32. Arguments are already checked by
// kernels/embedding.cpp.

#include "core/tensor_view.hpp"

namespace cookillm::host {

void embed_int8(const TensorView& out, const TensorView& ids, const TensorView& table,
                const TensorView& scales, int group_size);

void embed_bf16_f32(const TensorView& out, const TensorView& ids, const TensorView& table);

} // namespace cookillm::host
