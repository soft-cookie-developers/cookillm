#pragma once

// CUDA implementations of the f16-cache attention steps. Arguments are already checked by
// kernels/attention_f16kv.cpp. A slot or position outside the cache writes nothing, and its
// attention row is NaN.

#include "core/cuda_backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

namespace cookillm::cuda {

Status write_kv_f16(CudaBackend& backend, const TensorView& k_cache, const TensorView& v_cache,
                    const TensorView& k, const TensorView& v, const TensorView& slots,
                    const TensorView& positions);

Status attention_decode_f16kv(CudaBackend& backend, const TensorView& out, const TensorView& q,
                              const TensorView& k_cache, const TensorView& v_cache,
                              const TensorView& slots, const TensorView& positions, float scale,
                              const TensorView& workspace, const TensorView& selected,
                              const TensorView& counts);

} // namespace cookillm::cuda
