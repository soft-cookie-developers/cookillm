#pragma once

// Running a Gated DeltaNet layer through a decode schedule on any backend, for the host and GPU
// layer tests: the whole layer, the chain of its stages with every stage's output kept, and the
// stages fed reference inputs. Sequence s keeps its state in slot s.

#include "core/backend.hpp"
#include "core/device_arena.hpp"
#include "core/status.hpp"
#include "model/gated_deltanet.hpp"
#include "support/decode_plan.hpp"
#include "support/npy.hpp"

#include <string>
#include <vector>

namespace cookillm::testing {

// tools/ref/gated_deltanet.py's tensors for one layer, float32 [tokens, ...], and the recurrent
// state after the last token, [value_heads, value_dim, key_dim].
struct DeltaNetRefs {
  NpyF32 x;
  NpyF32 qkv;
  NpyF32 z;
  NpyF32 a;
  NpyF32 b;
  NpyF32 conv;
  NpyF32 core;
  NpyF32 normed;
  NpyF32 out;
  NpyF32 state;

  int tokens() const { return static_cast<int>(x.shape[0]); }
};

Result<DeltaNetRefs> load_deltanet_refs(const std::string& layer);

// Per sequence, each stage's output rows in token order, as float32, and the recurrent state
// after its last token. Stages a run does not produce stay empty.
struct DeltaNetRows {
  std::vector<float> qkv;
  std::vector<float> z;
  std::vector<float> a;
  std::vector<float> b;
  std::vector<float> conv;
  std::vector<float> core;
  std::vector<float> normed;
  std::vector<float> out;
  std::vector<float> state;
};

// In every run, token t of every sequence has the reference's row t as input, and the state is
// fresh. `state_arena` holds it for the run and has it back after.

// gated_deltanet_decode through the schedule; fills out.
Result<std::vector<DeltaNetRows>> run_deltanet_decode(Backend& backend, const GatedDeltaNet& layer,
                                                      const DecodeSteps& steps,
                                                      const DeltaNetRefs& refs, int seqs,
                                                      DeviceArena& state_arena,
                                                      DeviceArena& scratch);

// The stages chained from x as gated_deltanet_decode chains them, keeping every stage's output
// and the final state.
Result<std::vector<DeltaNetRows>> run_deltanet_chain(Backend& backend, const GatedDeltaNet& layer,
                                                     const DecodeSteps& steps,
                                                     const DeltaNetRefs& refs, int seqs,
                                                     DeviceArena& state_arena,
                                                     DeviceArena& scratch);

// The stateful stages on reference inputs: convolve on the reference qkv, recur on the reference
// conv, a and b, and norm on the reference core and z. Fills conv, core, normed and state.
Result<std::vector<DeltaNetRows>>
run_deltanet_stateful_on_refs(Backend& backend, const GatedDeltaNet& layer,
                              const DecodeSteps& steps, const DeltaNetRefs& refs, int seqs,
                              DeviceArena& state_arena, DeviceArena& scratch);

// The stateless stages on the reference's first `tokens` rows, all in one batch: project from x
// (fills qkv, z, a and b) and output from the reference normed values (fills out).
Result<DeltaNetRows> run_deltanet_stateless_on_refs(Backend& backend, const GatedDeltaNet& layer,
                                                    const DeltaNetRefs& refs, int tokens,
                                                    DeviceArena& scratch);

} // namespace cookillm::testing
