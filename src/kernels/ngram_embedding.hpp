#pragma once

// The elementwise steps of Qwen4's n-gram hash embedding block, which adds hashed n-gram
// embeddings into the hyper-connection streams of one layer. The table gather and the key and
// value projections run outside these kernels; per token, with streams [hc, dim]:
//
//   key, query  = per-stream RMSNorms of key_proj(e) and of the streams          (rms_norm_f32)
//   s[h]        = key[h] . query[h] / sqrt(dim)
//   gate[h]     = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))
//   gated[h]    = value_proj(e) * gate[h]                                        (ngram_gate)
//   c           = per-stream RMSNorm of gated                                    (rms_norm_f32)
//   streams    += gated + silu(depthwise causal conv of c, dilated)              (ngram_conv_add)

#include "core/backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm {

//   key, query  F32 [n, hc, dim], contiguous
//   value       F32 [n, dim], contiguous
//   gated       F32 [n, hc, dim], contiguous
Status ngram_gate(Backend& backend, const TensorView& gated, const TensorView& key,
                  const TensorView& query, const TensorView& value);

// streams[t] += gated[t] + silu(conv[t]), per channel c of the flattened [hc * dim] row:
//
//   conv[t, c] = sum_j weight[c, j] * x[c, t - (width - 1 - j) * dilation]
//
// where x is `in`, the inputs before t coming from the slot's history. The history keeps the
// last (width - 1) * dilation inputs per channel, oldest first, and takes in[t] afterwards. Rows
// are taken in order, so rows that share a slot (a sequence's consecutive tokens) see each other.
//
//   streams  F32 [n, channels], contiguous
//   gated    F32 [n, channels], contiguous
//   in       F32 [n, channels], contiguous
//   state    F32 [slots, channels, (width - 1) * dilation]
//   weight   F32 [channels, width]
//   slots    I32 [n]
//   after    F32 [n, channels, (width - 1) * dilation] contiguous, or an empty view: when given,
//            row t's slot history just after row t is also written to after[t], so that a step
//            whose later rows are dropped can take its state back to any row
Status ngram_conv_add(Backend& backend, const TensorView& streams, const TensorView& gated,
                      const TensorView& in, const TensorView& state, const TensorView& weight,
                      std::int64_t dilation, const TensorView& slots,
                      const TensorView& after = TensorView());

} // namespace cookillm
