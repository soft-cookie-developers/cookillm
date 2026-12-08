#pragma once

// A GGUF model split over several files, as llama.cpp's gguf-split writes them:
// <prefix>-00001-of-0000N.gguf through <prefix>-0000N-of-0000N.gguf, each carrying split.no,
// split.count and split.tensors.count. A file without split metadata is a one-file checkpoint.

#include "core/status.hpp"
#include "io/gguf.hpp"

#include <string>
#include <vector>

namespace cookillm {

struct GgufCheckpointTensor {
  const GgufTensorInfo* info = nullptr;
  const GgufFile* shard = nullptr;
};

class GgufCheckpoint {
public:
  // Opens `first_shard` and, when it is split, the other files named after it. Checks that every
  // file's split.no is its position, that split.count and split.tensors.count agree across files,
  // that the tensor total matches split.tensors.count, and that no name repeats across files.
  static Result<GgufCheckpoint> open(const std::string& first_shard);

  // Move-only: tensors() points into shards(). Moving keeps those addresses (vector buffers move
  // with their owner); a copy would not.
  GgufCheckpoint() = default;
  GgufCheckpoint(const GgufCheckpoint&) = delete;
  GgufCheckpoint& operator=(const GgufCheckpoint&) = delete;
  GgufCheckpoint(GgufCheckpoint&&) noexcept = default;
  GgufCheckpoint& operator=(GgufCheckpoint&&) noexcept = default;
  ~GgufCheckpoint() = default;

  // Files in split order. The first one holds the model's metadata.
  const std::vector<GgufFile>& shards() const { return shards_; }

  // Every tensor across all files, sorted by name.
  const std::vector<GgufCheckpointTensor>& tensors() const { return tensors_; }

  // A tensor with info == nullptr when absent.
  GgufCheckpointTensor find(const std::string& name) const;

private:
  std::vector<GgufFile> shards_;
  std::vector<GgufCheckpointTensor> tensors_;
};

// The path of file `index` (0-based) of `count`, given the first file's path, as llama.cpp names
// them. kInvalidArgument when `first_shard` does not end in -00001-of-<count>.gguf.
Result<std::string> gguf_shard_path(const std::string& first_shard, std::uint64_t index,
                                    std::uint64_t count);

} // namespace cookillm
