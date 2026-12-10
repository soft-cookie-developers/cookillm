#pragma once

// Attention over a selection of cached cells in float64, and a bound on how far a kernel that
// rounds as attention_prefill_f16kv does may be from it, worked out from the inputs themselves.

#include <cstdint>
#include <span>
#include <vector>

namespace cookillm::testing {

// One sequence's inputs on the host.
struct SparseAttentionInputs {
  std::int64_t heads = 0;
  std::int64_t kv_heads = 0;
  std::int64_t dim = 0;
  float scale = 0.0f;
  std::span<const float> q;         // [n, heads, dim]
  std::span<const std::uint16_t> k; // float16 bits, [capacity, kv_heads, dim]
  std::span<const std::uint16_t> v; // the same
};

// Row (t, h)'s attention in float64 over `cells`, and per value the bound on the error of a
// kernel that, as attention_prefill_f16kv:
//
// - rounds q to float16 and sums each score q . k in float32 over dim products;
// - scales the score by scale * log2(e) in float32, subtracts a running maximum and takes exp2f
//   (2 ulp), rescaling earlier sums by exp2f of the change of maximum once per chunk of cells;
// - rounds each weight to float16 (relative 2^-11, absolute 2^-25 below the normal range);
// - sums weights times values, and the weights, in float32, then multiplies by the reciprocal.
//
// With p_c the exact weights relative to the largest and rho_c the bound on the relative error
// of the computed weight, the weighted mean is off by at most
//   sum_c (p_c (e^rho_c - 1) + eta) |v_c - out| / D,   D = sum_c (p_c e^-rho_c - eta)
// (the difference of two weighted means is sum (p^_c - p_c)(v_c - out) / sum p^_c), plus the
// float32 sums' gamma over the `listed` cells the kernel passes through for the row's tile and
// `chunks` rescalings, applied to sum p^_c |v_c| / D and to |out|.
struct SparseAttentionRow {
  std::vector<double> want;
  std::vector<double> bound;
};

SparseAttentionRow sparse_attention_row(const SparseAttentionInputs& in, std::int64_t t,
                                        std::int64_t h, std::span<const std::int32_t> cells,
                                        std::int64_t listed, std::int64_t chunks);

} // namespace cookillm::testing
