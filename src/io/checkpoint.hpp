#pragma once

// A model directory's weights spread over several safetensors shards, located through
// model.safetensors.index.json. A directory with a single model.safetensors and no index works too.

#include "core/status.hpp"
#include "io/safetensors.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace cookillm {

struct CheckpointTensor {
  const TensorInfo* info = nullptr;
  const SafetensorsFile* shard = nullptr;
};

class ShardedCheckpoint {
public:
  // Opens every shard the index names (including extra files such as
  // model_extra_tensors.safetensors, which the index lists like any other shard) and checks that
  // the index and the shard headers agree: every indexed tensor is in the shard the index names,
  // and every tensor in a shard is indexed to that shard.
  static Result<ShardedCheckpoint> open(const std::string& model_dir);

  // Move-only: tensors() points into shards(). Moving keeps those addresses (vector buffers move
  // with their owner); a copy would not.
  ShardedCheckpoint() = default;
  ShardedCheckpoint(const ShardedCheckpoint&) = delete;
  ShardedCheckpoint& operator=(const ShardedCheckpoint&) = delete;
  ShardedCheckpoint(ShardedCheckpoint&&) noexcept = default;
  ShardedCheckpoint& operator=(ShardedCheckpoint&&) noexcept = default;
  ~ShardedCheckpoint() = default;

  const std::string& directory() const { return directory_; }

  // Shards in file name order.
  const std::vector<SafetensorsFile>& shards() const { return shards_; }

  // Every tensor across all shards, sorted by name.
  const std::vector<CheckpointTensor>& tensors() const { return tensors_; }

  // A tensor with info == nullptr when absent.
  CheckpointTensor find(const std::string& name) const;

private:
  std::string directory_;
  std::vector<SafetensorsFile> shards_;
  std::vector<CheckpointTensor> tensors_;
};

} // namespace cookillm
