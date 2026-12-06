#pragma once

// Host bookkeeping of the sequences that share one ModelCache: each holds a DeltaNet state slot and
// the attention cache blocks it has grown into, taken from a shared free list.

#include "core/status.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace cookillm {

// The host values of one decode step's batch tensors, one row per sequence in the step.
struct StepTensors {
  std::vector<std::int32_t> positions;    // [seqs, 3], the new token's index on all three axes
  std::vector<std::int32_t> cache_slots;  // [seqs], block * block_size + offset
  std::vector<std::int32_t> block_tables; // [seqs, max_blocks], unused entries -1
  std::vector<std::int32_t> context_lens; // [seqs], the new token included
  std::vector<std::int32_t> state_slots;  // [seqs]
};

class SequenceTable {
public:
  // Room for `slots` sequences at once, sharing `blocks` cache blocks of `block_size` tokens, each
  // sequence holding at most `max_blocks` of them.
  SequenceTable(std::int64_t slots, std::int64_t blocks, std::int64_t block_size,
                std::int64_t max_blocks);

  std::int64_t max_blocks() const { return max_blocks_; }
  std::int64_t max_tokens() const { return max_blocks_ * block_size_; }

  // Starts an empty sequence and returns its id, which is also its state slot. kOutOfMemory when
  // every slot is taken. The caller must clear the slot's state before the first step.
  Result<int> add();

  // Ends a sequence and gives back its slot and blocks.
  Status remove(int seq);

  // Tokens the sequence holds so far.
  Result<std::int64_t> length(int seq) const;

  // The tensors for a step in which each of `seqs` appends one token, in that order, growing into a
  // new block where it needs one. kOutOfRange when a sequence would pass max_tokens and
  // kOutOfMemory when no block is free; either way nothing changes. A sequence may appear only once
  // per step.
  Result<StepTensors> step(std::span<const int> seqs);

private:
  struct Sequence {
    bool active = false;
    std::int64_t length = 0;
    std::vector<std::int32_t> blocks;
  };

  Status check(int seq) const;

  std::int64_t block_size_;
  std::int64_t max_blocks_;
  std::vector<Sequence> sequences_;
  std::vector<std::int32_t> free_blocks_; // taken from the back
};

} // namespace cookillm
