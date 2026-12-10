#pragma once

// Running a loaded model for the host and GPU model tests: its decode written out stage by stage,
// to hold model_decode to the stages it chains, and helpers over Generator.

#include "core/backend.hpp"
#include "core/status.hpp"
#include "model/model.hpp"
#include "runtime/generator.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace cookillm::testing {

// The model's decode of `ids`, one token per step for a single sequence, with every stage called
// directly: embedding, then per layer the fused norm, the mixer's own decode, the fused norm and
// the MLP, then the final norm and lm_head. Returns float32 logits, one row per token.
Result<std::vector<std::vector<float>>> decode_stage_by_stage(Backend& backend, const Model& model,
                                                              std::span<const std::int32_t> ids);

// The same through Generator::step.
Result<std::vector<std::vector<float>>> decode_with_generator(Backend& backend, const Model& model,
                                                              std::span<const std::int32_t> ids);

} // namespace cookillm::testing
