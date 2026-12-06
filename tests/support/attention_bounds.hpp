#pragma once

// Checking a full attention layer's stages against tools/ref/full_attention.py. A stage fed the
// reference's own inputs must match within its own rounding. A stage fed the chain's outputs is
// held to its own rounding plus the error its inputs already carry, worked out from those inputs,
// so a one step difference upstream is not mistaken for a kernel bug, and a kernel bug still is.

#include "core/status.hpp"
#include "io/checkpoint.hpp"
#include "model/full_attention.hpp"
#include "support/attention_run.hpp"
#include "support/compare.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace cookillm::testing {

// What the checks need to know about a layer, read on the host.
struct AttentionLayerFacts {
  std::int64_t heads = 0;
  std::int64_t kv_heads = 0;
  std::int64_t head_dim = 0;
  double eps = 0.0;
  RopeTable rope;
  std::vector<float> q_norm; // [head_dim]
  std::vector<float> k_norm;
  std::vector<float> o_proj_abs; // |o_proj| dequantized, [hidden, heads * head_dim]
};

Result<AttentionLayerFacts> load_attention_facts(const ShardedCheckpoint& checkpoint,
                                                 const std::string& layer,
                                                 const FullAttention& attention);

struct StageCheck {
  std::string stage;
  CloseStats stats;
};

// Checks one sequence of run_attention_chain against the reference, for as many tokens as the
// rows hold:
//   v, gate   the projections, one bf16 step plus the int4_linear slack
//   q, k      the projections' bound carried through the norm and RoPE, plus one step
//   gated     attention recomputed in float64 from the chain's own q, gate, k and v, with the
//             model code's rounding points, within attend's bound (below)
//   out       one step plus the int4_linear slack, plus |o_proj| applied to how far the chain's
//             gated values are from the reference's
std::vector<StageCheck> check_chain(const AttentionRows& rows, const AttentionRefs& refs,
                                    const AttentionLayerFacts& facts);

// Checks one sequence of run_attention_stages_on_refs. attend rounds twice, attention to bf16 and
// then the product with bf16(sigmoid(gate)), so gated may be one of its own steps off plus one
// attention step (and the slack of that sum) scaled by the gate. output's out is one step plus
// the int4_linear slack.
std::vector<StageCheck> check_stages_on_refs(const AttentionRows& rows, const AttentionRefs& refs);

} // namespace cookillm::testing
