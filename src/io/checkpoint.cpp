#include "io/checkpoint.hpp"

#include "io/json_file.hpp"

#include <algorithm>
#include <filesystem>
#include <map>
#include <set>
#include <utility>

namespace cookillm {
namespace {

namespace fs = std::filesystem;

constexpr const char* kIndexName = "model.safetensors.index.json";
constexpr const char* kSingleShardName = "model.safetensors";

// tensor name -> shard file name, from the index's "weight_map".
Result<std::map<std::string, std::string>> read_weight_map(const std::string& index_path) {
  nlohmann::json index;
  COOKILLM_ASSIGN_OR_RETURN(index, read_json_file(index_path));
  const auto map_it = index.find("weight_map");
  if (map_it == index.end() || !map_it->is_object()) {
    return Status(StatusCode::kParseError, index_path + ": weight_map is missing or not an object");
  }
  std::map<std::string, std::string> weight_map;
  for (const auto& [tensor, shard] : map_it->items()) {
    if (!shard.is_string()) {
      return Status(StatusCode::kParseError,
                    index_path + ": weight_map entry for " + tensor + " is not a string");
    }
    const std::string shard_name = shard.get<std::string>();
    // Shard names are plain file names inside the model directory.
    if (shard_name.empty() || shard_name.find('/') != std::string::npos || shard_name == "." ||
        shard_name == "..") {
      return Status(StatusCode::kParseError,
                    index_path + ": shard name \"" + shard_name + "\" is not a plain file name");
    }
    weight_map.emplace(tensor, shard_name);
  }
  return weight_map;
}

} // namespace

Result<ShardedCheckpoint> ShardedCheckpoint::open(const std::string& model_dir) {
  ShardedCheckpoint checkpoint;
  checkpoint.directory_ = model_dir;

  const fs::path dir(model_dir);
  const fs::path index_path = dir / kIndexName;
  std::error_code ec;
  const bool has_index = fs::exists(index_path, ec);

  std::map<std::string, std::string> weight_map;
  std::set<std::string> shard_names;
  if (has_index) {
    COOKILLM_ASSIGN_OR_RETURN(weight_map, read_weight_map(index_path.string()));
    for (const auto& entry : weight_map) {
      shard_names.insert(entry.second);
    }
    if (shard_names.empty()) {
      return Status(StatusCode::kParseError, index_path.string() + ": weight_map is empty");
    }
  } else {
    if (!fs::exists(dir / kSingleShardName, ec)) {
      return Status(StatusCode::kNotFound,
                    model_dir + " has neither " + kIndexName + " nor " + kSingleShardName);
    }
    shard_names.insert(kSingleShardName);
  }

  checkpoint.shards_.reserve(shard_names.size());
  for (const std::string& name : shard_names) {
    SafetensorsFile shard;
    COOKILLM_ASSIGN_OR_RETURN(shard, SafetensorsFile::open((dir / name).string()));
    checkpoint.shards_.push_back(std::move(shard));
  }

  // shards_ no longer changes size, so pointers into it stay valid.
  for (const SafetensorsFile& shard : checkpoint.shards_) {
    const std::string shard_name = fs::path(shard.path()).filename().string();
    for (const TensorInfo& info : shard.tensors()) {
      if (has_index) {
        const auto it = weight_map.find(info.name);
        if (it == weight_map.end()) {
          return Status(StatusCode::kParseError,
                        shard.path() + " holds " + info.name + ", which the index does not list");
        }
        if (it->second != shard_name) {
          return Status(StatusCode::kParseError, info.name + " is in " + shard_name +
                                                     " but the index places it in " + it->second);
        }
      }
      checkpoint.tensors_.push_back(CheckpointTensor{&info, &shard});
    }
  }

  std::sort(checkpoint.tensors_.begin(), checkpoint.tensors_.end(),
            [](const CheckpointTensor& a, const CheckpointTensor& b) {
              return a.info->name < b.info->name;
            });
  // A name appearing twice can only come from two shards, since each shard's names are unique
  // JSON keys; with an index this is already caught above.
  const auto duplicate =
      std::adjacent_find(checkpoint.tensors_.begin(), checkpoint.tensors_.end(),
                         [](const CheckpointTensor& a, const CheckpointTensor& b) {
                           return a.info->name == b.info->name;
                         });
  if (duplicate != checkpoint.tensors_.end()) {
    return Status(StatusCode::kParseError,
                  duplicate->info->name + " appears in more than one shard");
  }
  if (has_index && checkpoint.tensors_.size() != weight_map.size()) {
    for (const auto& [tensor, shard_name] : weight_map) {
      if (checkpoint.find(tensor).info == nullptr) {
        return Status(StatusCode::kParseError,
                      "the index places " + tensor + " in " + shard_name + ", which lacks it");
      }
    }
  }
  return checkpoint;
}

CheckpointTensor ShardedCheckpoint::find(const std::string& name) const {
  const auto it = std::lower_bound(
      tensors_.begin(), tensors_.end(), name,
      [](const CheckpointTensor& t, const std::string& key) { return t.info->name < key; });
  if (it == tensors_.end() || it->info->name != name) {
    return {};
  }
  return *it;
}

} // namespace cookillm
