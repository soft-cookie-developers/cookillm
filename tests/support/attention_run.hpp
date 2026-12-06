#pragma once

// Running a full attention layer through a decode schedule on any backend, for the host and GPU
// layer tests: the whole layer, the chain of its stages with every stage's output kept, and the
// stages fed reference inputs.

#include "core/backend.hpp"
#include "core/device_arena.hpp"
#include "core/status.hpp"
#include "model/full_attention.hpp"
#include "support/decode_plan.hpp"
#include "support/npy.hpp"

#include <string>
#include <vector>

namespace cookillm::testing {

// tools/ref/full_attention.py's tensors for one layer, each float32 [tokens, ...].
struct AttentionRefs {
  NpyF32 x;
  NpyF32 q_raw; // q before q_norm
  NpyF32 k_raw; // k before k_norm
  NpyF32 q;
  NpyF32 gate;
  NpyF32 k;
  NpyF32 v;
  NpyF32 attn;
  NpyF32 gated;
  NpyF32 out;

  int tokens() const { return static_cast<int>(x.shape[0]); }
};

Result<AttentionRefs> load_attention_refs(const std::string& layer);

// Per sequence, each stage's output rows in token order, as float32. Stages a run does not
// produce stay empty.
struct AttentionRows {
  std::vector<float> q;     // [tokens, heads * head_dim]
  std::vector<float> gate;  // [tokens, heads * head_dim]
  std::vector<float> k;     // [tokens, kv_heads * head_dim]
  std::vector<float> v;     // [tokens, kv_heads * head_dim]
  std::vector<float> gated; // [tokens, heads * head_dim]
  std::vector<float> out;   // [tokens, hidden]
};

// A decode schedule: each step a batch of (sequence, token) entries, every sequence's tokens in
// order. Token t of every sequence has the reference's row t as input.
using DecodeSteps = std::vector<std::vector<DecodePlan::Entry>>;

// full_attention_decode through the schedule; fills out only.
Result<std::vector<AttentionRows>>
run_attention_decode(Backend& backend, const FullAttention& attention, const KvCacheLayer& cache,
                     const DecodePlan& plan, const DecodeSteps& steps, const AttentionRefs& refs,
                     int seqs, DeviceArena& scratch);

// The stages chained from x as full_attention_decode chains them, keeping every stage's output.
Result<std::vector<AttentionRows>>
run_attention_chain(Backend& backend, const FullAttention& attention, const KvCacheLayer& cache,
                    const DecodePlan& plan, const DecodeSteps& steps, const AttentionRefs& refs,
                    int seqs, DeviceArena& scratch);

// attend on the reference q, gate, k and v, and output on the reference gated values; fills gated
// and out.
Result<std::vector<AttentionRows>>
run_attention_stages_on_refs(Backend& backend, const FullAttention& attention,
                             const KvCacheLayer& cache, const DecodePlan& plan,
                             const DecodeSteps& steps, const AttentionRefs& refs, int seqs,
                             DeviceArena& scratch);

} // namespace cookillm::testing
