#include "support/decode_plan.hpp"

#include <algorithm>
#include <numeric>
#include <random>

namespace cookillm::testing {

DecodePlan::DecodePlan(int seqs, int max_blocks, int block_size)
    : seqs_(seqs), max_blocks_(max_blocks), block_size_(block_size),
      tables_(static_cast<std::size_t>(seqs * max_blocks)) {
  std::iota(tables_.begin(), tables_.end(), 0);
  std::mt19937 generator(20261206);
  std::shuffle(tables_.begin(), tables_.end(), generator);
}

DecodeStepTensors DecodePlan::step(const std::vector<Entry>& entries) const {
  DecodeStepTensors tensors;
  for (const Entry& entry : entries) {
    const auto row = tables_.begin() + entry.seq * max_blocks_;
    tensors.block_tables.insert(tensors.block_tables.end(), row, row + max_blocks_);
    for (int axis = 0; axis < 3; ++axis) {
      tensors.positions.push_back(entry.token);
    }
    const std::int32_t block = row[entry.token / block_size_];
    tensors.slots.push_back(block * block_size_ + entry.token % block_size_);
    tensors.context_lens.push_back(entry.token + 1);
  }
  return tensors;
}

} // namespace cookillm::testing
