#pragma once

// CUDA implementations of the q4_0 cache steps. Arguments are already checked by
// kernels/kv_q4_0.cpp. A slot or position outside the cache writes nothing, and its attention
// row is NaN.

#include "core/cuda_backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm::cuda {

Status write_kv_q4_0(CudaBackend& backend, const TensorView& k_cache, const TensorView& v_cache,
                     const TensorView& k, const TensorView& v, const TensorView& slots,
                     const TensorView& positions);

Status rotate_heads_f32(CudaBackend& backend, const TensorView& x, std::int64_t block);

Status attention_decode_q4kv(CudaBackend& backend, const TensorView& out, const TensorView& q,
                             const TensorView& k_cache, const TensorView& v_cache,
                             const TensorView& slots, const TensorView& positions, float scale,
                             const TensorView& workspace, const TensorView& selected,
                             const TensorView& counts);

} // namespace cookillm::cuda
