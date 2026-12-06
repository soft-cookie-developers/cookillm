#pragma once

// Checking a Gated DeltaNet layer's stages against tools/ref/gated_deltanet.py. Each stage is held
// to its own rounding: a float64 recomputation with the same rounding points gives the value it
// should round to, and a first-order bound on its float32 arithmetic gives how far it may stray.
// For the recurrence that bound is carried through every step of the state, so drift over a long
// sequence is bounded by derivation rather than by a tuned tolerance. A stage fed the reference's
// inputs is compared with the reference, whose float32 arithmetic may stray as far again; a stage
// in the chain is compared with the recomputation from the chain's own inputs.

#include "core/status.hpp"
#include "io/checkpoint.hpp"
#include "model/gated_deltanet.hpp"
#include "support/compare.hpp"
#include "support/deltanet_run.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace cookillm::testing {

// What the checks need to know about a layer, read on the host.
struct DeltaNetFacts {
  std::int64_t key_heads = 0;
  std::int64_t value_heads = 0;
  std::int64_t key_dim = 0;
  std::int64_t value_dim = 0;
  std::int64_t conv_width = 0;
  double eps = 0.0;
  std::vector<float> conv_weight;  // [conv_channels, conv_width]
  std::vector<float> a_log;        // [value_heads]
  std::vector<float> dt_bias;      // [value_heads]
  std::vector<float> norm;         // [value_dim]
  std::vector<float> out_proj_abs; // |out_proj| [hidden, value_heads * value_dim]

  std::int64_t conv_channels() const { return 2 * key_heads * key_dim + value_heads * value_dim; }
};

Result<DeltaNetFacts> load_deltanet_facts(const ShardedCheckpoint& checkpoint,
                                          const std::string& layer, const GatedDeltaNet& net);

// One sequence of run_deltanet_chain, for as many tokens as its rows hold:
//   qkv, z, a, b  the projections, one bf16 step plus the linear slack
//   conv          the conv recomputed from the chain's own qkv
//   core, state   the recurrence recomputed from the chain's own conv, a and b
//   normed        the gated norm recomputed from the chain's own core and z
//   out           one step plus the linear slack, plus |out_proj| applied to how far the chain's
//                 normed values are from the reference's
std::vector<StageCheck> check_deltanet_chain(const DeltaNetRows& rows, const DeltaNetRefs& refs,
                                             const DeltaNetFacts& facts);

// One sequence of run_deltanet_stateful_on_refs against the reference's conv, core, state and
// normed values.
std::vector<StageCheck> check_deltanet_stateful_on_refs(const DeltaNetRows& rows,
                                                        const DeltaNetRefs& refs,
                                                        const DeltaNetFacts& facts);

// run_deltanet_stateless_on_refs against the reference's projections and output: one bf16 step
// plus the linear slack.
std::vector<StageCheck> check_deltanet_stateless_on_refs(const DeltaNetRows& rows,
                                                         const DeltaNetRefs& refs);

} // namespace cookillm::testing
