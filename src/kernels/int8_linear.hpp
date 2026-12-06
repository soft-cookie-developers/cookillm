#pragma once

// Linear layers with int8 weights, as the checkpoint quantizes lm_head: y = x W^T for bf16
// activations.

#include "core/backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm {

// The weights of one int8 linear layer in the compressed-tensors pack-quantized layout, which every
// backend multiplies as it is:
//
//   weight  I32 [out, in / 4]              column j sits in bits 8 * (j % 4) of word j / 4, stored
//                                          as q + 128 so q is in [-128, 127]
//   scales  F16 [out, in / group_size]     one scale per group of columns
struct Int8Linear {
  TensorView weight;
  TensorView scales;
  std::int64_t in_features = 0;
  std::int64_t out_features = 0;
  int group_size = 0;
};

// An Int8Linear over checkpoint tensors already on the backend's device, after checking that their
// shapes agree. group_size must be a positive multiple of 4 that divides in.
Result<Int8Linear> make_int8_linear(const Backend& backend, const TensorView& weight,
                                    const TensorView& scales, int group_size);

// out (BF16 [rows, out]) = in (BF16 [rows, in]) times the weights transposed, the way vLLM's Marlin
// kernel multiplies uint8b128 weights with bf16 activations: each weight is bf16(q * scale) with
// the scale first rounded to bf16, and sums are accumulated in float32 and rounded to bf16 once.
// `rows` may be zero.
Status int8_linear(Backend& backend, const TensorView& out, const TensorView& in,
                   const Int8Linear& weights);

} // namespace cookillm
