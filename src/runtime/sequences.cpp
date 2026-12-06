#include "runtime/sequences.hpp"

#include <algorithm>
#include <string>

namespace cookillm {
namespace {

Status invalid(const std::string& what) {
  return Status(StatusCode::kInvalidArgument, "sequences: " + what);
}

Status exhausted(const std::string& what) {
  return Status(StatusCode::kOutOfMemory, "sequences: " + what);
}

} // namespace

SequenceTable::SequenceTable(std::int64_t slots, std::int64_t blocks, std::int64_t block_size,
                             std::int64_t max_blocks)
    : block_size_(block_size), max_blocks_(max_blocks),
      sequences_(static_cast<std::size_t>(slots)) {
  // Handed out lowest first.
  for (std::int64_t b = blocks - 1; b >= 0; --b) {
    free_blocks_.push_back(static_cast<std::int32_t>(b));
  }
}

Status SequenceTable::check(int seq) const {
  if (seq < 0 || seq >= static_cast<int>(sequences_.size()) ||
      !sequences_[static_cast<std::size_t>(seq)].active) {
    return invalid("no sequence " + std::to_string(seq));
  }
  return Status::ok();
}

Result<int> SequenceTable::add() {
  for (std::size_t s = 0; s < sequences_.size(); ++s) {
    if (!sequences_[s].active) {
      sequences_[s] = Sequence{true, 0, {}};
      return static_cast<int>(s);
    }
  }
  return exhausted("all " + std::to_string(sequences_.size()) + " slots are taken");
}

Status SequenceTable::remove(int seq) {
  COOKILLM_RETURN_IF_ERROR(check(seq));
  Sequence& sequence = sequences_[static_cast<std::size_t>(seq)];
  free_blocks_.insert(free_blocks_.end(), sequence.blocks.rbegin(), sequence.blocks.rend());
  sequence = Sequence{};
  return Status::ok();
}

Result<std::int64_t> SequenceTable::length(int seq) const {
  COOKILLM_RETURN_IF_ERROR(check(seq));
  return sequences_[static_cast<std::size_t>(seq)].length;
}

Result<StepTensors> SequenceTable::step(std::span<const int> seqs) {
  std::int64_t new_blocks = 0;
  for (std::size_t i = 0; i < seqs.size(); ++i) {
    COOKILLM_RETURN_IF_ERROR(check(seqs[i]));
    if (std::find(seqs.begin(), seqs.begin() + static_cast<std::ptrdiff_t>(i), seqs[i]) !=
        seqs.begin() + static_cast<std::ptrdiff_t>(i)) {
      return invalid("sequence " + std::to_string(seqs[i]) + " appears twice in one step");
    }
    const Sequence& sequence = sequences_[static_cast<std::size_t>(seqs[i])];
    if (sequence.length >= max_tokens()) {
      return Status(StatusCode::kOutOfRange, "sequences: sequence " + std::to_string(seqs[i]) +
                                                 " holds its maximum of " +
                                                 std::to_string(max_tokens()) + " tokens");
    }
    new_blocks += sequence.length % block_size_ == 0 ? 1 : 0;
  }
  if (new_blocks > static_cast<std::int64_t>(free_blocks_.size())) {
    return exhausted("the step needs " + std::to_string(new_blocks) + " new blocks and " +
                     std::to_string(free_blocks_.size()) + " are free");
  }

  StepTensors tensors;
  for (const int seq : seqs) {
    Sequence& sequence = sequences_[static_cast<std::size_t>(seq)];
    if (sequence.length % block_size_ == 0) {
      sequence.blocks.push_back(free_blocks_.back());
      free_blocks_.pop_back();
    }
    const auto token = static_cast<std::int32_t>(sequence.length);
    for (int axis = 0; axis < 3; ++axis) {
      tensors.positions.push_back(token);
    }
    const std::int64_t block = sequence.blocks[static_cast<std::size_t>(token / block_size_)];
    tensors.cache_slots.push_back(
        static_cast<std::int32_t>(block * block_size_ + token % block_size_));
    tensors.block_tables.insert(tensors.block_tables.end(), sequence.blocks.begin(),
                                sequence.blocks.end());
    tensors.block_tables.insert(tensors.block_tables.end(),
                                static_cast<std::size_t>(max_blocks_) - sequence.blocks.size(), -1);
    tensors.context_lens.push_back(token + 1);
    tensors.state_slots.push_back(seq);
    ++sequence.length;
  }
  return tensors;
}

} // namespace cookillm
