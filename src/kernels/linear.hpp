#pragma once

// Linear layers with int4 weights: y = x W^T for bf16 activations, the matmul every projection
// in the model runs.

#include "core/backend.hpp"
#include "core/device_arena.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstddef>
#include <cstdint>

namespace cookillm {

// The weights of one int4 linear layer, prepared for one backend. `weight` and `scales` are in
// that backend's layout:
//
//   host  as in the checkpoint: weight I32 [out, in / 8], scales F16 [out, in / group_size]
//         or, when HostBackendOptions::dequantize_int4 is set, the weights Marlin multiplies
//         with: weight BF16 [out, in], scales empty
//   cuda  Marlin's tile layout: weight I32 [in / 16, out * 2], scales BF16 [in / group_size, out]
struct Int4Linear {
  TensorView weight;
  TensorView scales;
  std::int64_t in_features = 0;
  std::int64_t out_features = 0;
  int group_size = 0;
};

// Prepares checkpoint weights for int4_linear on `backend`. `packed` (I32 [out, in / 8]) and
// `scales` (F16 [out, in / group_size]) are the compressed-tensors pack-quantized tensors, already
// on the backend's device, for example from upload_tensor(). Any memory the prepared layout needs
// comes from `arena`, which then holds everything the prepared weights refer to; temporary
// memory is given back before returning, and a failure leaves the arena as it was. The inputs may
// be released once the work queued here has run.
//
// The CUDA backend supports group_size 128 with out a multiple of 64 and in a multiple of 128.
Result<Int4Linear> prepare_int4_linear(Backend& backend, DeviceArena& arena,
                                       const TensorView& packed, const TensorView& scales,
                                       int group_size);

// Arena capacity the prepared weights of an out x in layer need on `backend`: each allocation
// rounded up to kAllocationAlignment, so an arena of this many free bytes always fits them.
// Temporary memory prepare uses is not included.
std::size_t int4_linear_weight_bytes(const Backend& backend, std::int64_t out_features,
                                     std::int64_t in_features, int group_size);

// out (BF16 [rows, out]) = in (BF16 [rows, in]) times the weights transposed. Each weight is
// q * scale with the scale rounded to bf16 and the product rounded to bf16, the values Marlin
// multiplies with; sums are accumulated in fp32 and rounded to bf16 once. Temporary memory comes
// from `scratch` and is given back before returning. `rows` may be zero.
Status int4_linear(Backend& backend, const TensorView& out, const TensorView& in,
                   const Int4Linear& weights, DeviceArena& scratch);

} // namespace cookillm
