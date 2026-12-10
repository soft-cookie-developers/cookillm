#pragma once

// Token embedding lookups: from a table quantized to int8, and from a BF16 table.

#include "core/backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

namespace cookillm {

// out[t] = row ids[t] of the table, dequantized. The table is symmetric int8 in the
// compressed-tensors pack-quantized layout, which is how the checkpoint stores embed_tokens:
//
//   table   I32 [vocab, hidden / 4]            column j of a row sits in bits 8 * (j % 4) of word
//                                              j / 4, stored as q + 128 so q is in [-128, 127]
//   scales  BF16 [vocab, hidden / group_size]  one scale per group of columns
//   ids     I32 [tokens]
//   out     BF16 [tokens, hidden]              bf16(q * scale), as compressed-tensors dequantizes
//
// A row for an id outside [0, vocab) is all NaN, so a bad id shows up downstream instead of reading
// outside the table. All tensors must be contiguous and on the backend's device. group_size must be
// a positive multiple of 4.
Status embed_int8(Backend& backend, const TensorView& out, const TensorView& ids,
                  const TensorView& table, const TensorView& scales, int group_size);

// out[t] = row ids[t] of a BF16 table, widened to float32, as ggml_get_rows reads a BF16 token
// embedding.
//
//   table  BF16 [vocab, hidden], contiguous
//   ids    I32 [tokens]
//   out    F32 [tokens, hidden], contiguous
//
// A row for an id outside [0, vocab) is all NaN.
Status embed_bf16_f32(Backend& backend, const TensorView& out, const TensorView& ids,
                      const TensorView& table);

} // namespace cookillm
