#pragma once

// Host bookkeeping for decode tests: sequences whose tokens sit in cache blocks handed out in a
// scrambled order, and the per-step batch tensors that describe them.

#include <cstdint>
#include <vector>

namespace cookillm::testing {

struct DecodeStepTensors {
  std::vector<std::int32_t> positions;    // [seqs, 3]
  std::vector<std::int32_t> slots;        // [seqs]
  std::vector<std::int32_t> block_tables; // [seqs, max_blocks], one row per entry
  std::vector<std::int32_t> context_lens; // [seqs]
};

class DecodePlan {
public:
  // Room for `seqs` sequences of up to max_blocks * block_size tokens each. Blocks are given out
  // from a fixed scramble, so neighbouring tokens of a sequence are rarely in neighbouring blocks.
  DecodePlan(int seqs, int max_blocks, int block_size);

  int blocks() const { return seqs_ * max_blocks_; }
  int max_blocks() const { return max_blocks_; }

  struct Entry {
    int seq;
    int token; // 0, 1, ...: the token's index in its sequence, and its position on all three axes
  };

  // The tensors for a step in which each entry's sequence appends that token, in entry order.
  DecodeStepTensors step(const std::vector<Entry>& entries) const;

private:
  int seqs_;
  int max_blocks_;
  int block_size_;
  std::vector<std::int32_t> tables_; // [seqs, max_blocks]
};

// A decode schedule: each step a batch of (sequence, token) entries, every sequence's tokens in
// order.
using DecodeSteps = std::vector<std::vector<DecodePlan::Entry>>;

} // namespace cookillm::testing
