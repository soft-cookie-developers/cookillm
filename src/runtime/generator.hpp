#pragma once

// Running a loaded model over sequences: the cache, its bookkeeping and the step tensors, a decode
// step for a batch of sequences, and generation from a prompt, whose prompt is fed as one decode
// step per token.

#include "core/backend.hpp"
#include "core/device_arena.hpp"
#include "core/status.hpp"
#include "model/model.hpp"
#include "runtime/generation.hpp"
#include "runtime/sequences.hpp"

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace cookillm {

struct GeneratorLimits {
  int max_seqs = 1;      // sequences at once, each with its own DeltaNet state
  int max_tokens = 4096; // tokens per sequence, prompt included
  int block_size = 16;   // tokens per attention cache block
};

class Generator {
public:
  // The cache and working memory for `limits`, on the backend of `model`. The model must outlive
  // the generator.
  static Result<Generator> create(Backend& backend, const Model& model,
                                  const GeneratorLimits& limits);

  // Bytes of device memory create() takes for `limits`.
  static std::size_t memory_bytes(const Model& model, const GeneratorLimits& limits);

  // Starts an empty sequence with a cleared state.
  Result<int> add_sequence();
  Status remove_sequence(int seq);

  // One decode step: each of `seqs` appends the matching token of `ids`. Returns the float32
  // logits, [seqs.size(), vocab], row i for seqs[i].
  Result<std::vector<float>> step(std::span<const int> seqs, std::span<const std::int32_t> ids);

  // A step that returns the logits of the entries `outputs` names, in increasing order:
  // [outputs.size(), vocab], row i for entry outputs[i].
  Result<std::vector<float>> step(std::span<const int> seqs, std::span<const std::int32_t> ids,
                                  std::span<const int> outputs);

  // The most tokens one step takes: one, as each step advances each sequence by one token.
  int max_step_tokens() const { return 1; }

  // Feeds `prompt` to a new sequence one token per step, then samples up to max_new_tokens.
  // The sequence is removed before returning.
  Result<Generation> generate(std::span<const std::int32_t> prompt, const GenerateOptions& options);

private:
  Generator(Backend& backend, const Model& model, DeviceArena cache_arena, DeviceArena scratch,
            ModelCache cache, SequenceTable sequences)
      : backend_(&backend), model_(&model), cache_arena_(std::move(cache_arena)),
        scratch_(std::move(scratch)), cache_(std::move(cache)), sequences_(std::move(sequences)) {}

  Backend* backend_;
  const Model* model_;
  DeviceArena cache_arena_;
  DeviceArena scratch_;
  ModelCache cache_;
  SequenceTable sequences_;
};

} // namespace cookillm
