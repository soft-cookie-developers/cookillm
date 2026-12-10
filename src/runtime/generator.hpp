#pragma once

// Running a loaded model over sequences: the cache, its bookkeeping and the step tensors, a decode
// step for a batch of sequences, and generation from a prompt, whose prompt is fed as one decode
// step per token.

#include "core/backend.hpp"
#include "core/device_arena.hpp"
#include "core/status.hpp"
#include "model/model.hpp"
#include "runtime/sampler.hpp"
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

struct GenerateOptions {
  int max_new_tokens = 64;
  SamplingParams sampling;
  // Generation ends after producing one of these; it is kept in the output.
  std::vector<std::int32_t> stop_ids;
  // Called with each new token as soon as it is chosen.
  std::function<void(std::int32_t)> on_token;
};

struct Generation {
  std::vector<std::int32_t> tokens; // the new tokens
  bool stopped = false;             // ended on a stop id rather than the token limit
  double prompt_seconds = 0.0;      // feeding the prompt, up to its last logits
  double decode_seconds = 0.0;      // every step after that
  int decode_steps = 0;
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
