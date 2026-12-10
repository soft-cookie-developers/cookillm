#include "io/gguf_checkpoint.hpp"

#include <algorithm>
#include <cstdio>
#include <optional>
#include <utility>

namespace cookillm {
namespace {

constexpr const char* kSplitNo = "split.no";
constexpr const char* kSplitCount = "split.count";
constexpr const char* kSplitTensors = "split.tensors.count";

// "-%05d-of-%05d.gguf", llama.cpp's split suffix.
std::string split_suffix(std::uint64_t number, std::uint64_t count) {
  char buffer[64];
  std::snprintf(buffer, sizeof(buffer), "-%05llu-of-%05llu.gguf",
                static_cast<unsigned long long>(number), static_cast<unsigned long long>(count));
  return buffer;
}

// The value of an optional split key: nullopt when absent, an error when malformed.
Result<std::optional<std::uint64_t>> optional_uint(const GgufFile& file, const char* key) {
  if (file.find_metadata(key) == nullptr) {
    return std::optional<std::uint64_t>();
  }
  std::uint64_t value = 0;
  COOKILLM_ASSIGN_OR_RETURN(value, file.metadata_uint(key));
  return std::optional<std::uint64_t>(value);
}

Status expect_split_key(const GgufFile& file, const char* key, std::uint64_t expected) {
  std::uint64_t value = 0;
  COOKILLM_ASSIGN_OR_RETURN(value, file.metadata_uint(key));
  if (value != expected) {
    return Status(StatusCode::kParseError, file.path() + ": " + key + " is " +
                                               std::to_string(value) + ", expected " +
                                               std::to_string(expected));
  }
  return Status::ok();
}

} // namespace

Result<std::string> gguf_shard_path(const std::string& first_shard, std::uint64_t index,
                                    std::uint64_t count) {
  const std::string first = split_suffix(1, count);
  if (first_shard.size() <= first.size() || !first_shard.ends_with(first)) {
    return Status(StatusCode::kInvalidArgument,
                  first_shard + ": a split model's first file must end in " + first);
  }
  return first_shard.substr(0, first_shard.size() - first.size()) + split_suffix(index + 1, count);
}

Result<GgufCheckpoint> GgufCheckpoint::open(const std::string& first_shard) {
  GgufCheckpoint result;
  GgufFile first;
  COOKILLM_ASSIGN_OR_RETURN(first, GgufFile::open(first_shard));

  std::optional<std::uint64_t> count;
  COOKILLM_ASSIGN_OR_RETURN(count, optional_uint(first, kSplitCount));
  std::optional<std::uint64_t> number;
  COOKILLM_ASSIGN_OR_RETURN(number, optional_uint(first, kSplitNo));
  std::optional<std::uint64_t> declared_tensors;
  COOKILLM_ASSIGN_OR_RETURN(declared_tensors, optional_uint(first, kSplitTensors));

  if (number.value_or(0) != 0) {
    return Status(StatusCode::kInvalidArgument, first_shard + ": this is split file " +
                                                    std::to_string(*number + 1) +
                                                    "; open the first one");
  }
  if (count && *count == 0) {
    return Status(StatusCode::kParseError, first_shard + ": split.count is 0");
  }
  result.shards_.push_back(std::move(first));

  for (std::uint64_t i = 1; i < count.value_or(1); ++i) {
    std::string path;
    COOKILLM_ASSIGN_OR_RETURN(path, gguf_shard_path(first_shard, i, *count));
    GgufFile shard;
    COOKILLM_ASSIGN_OR_RETURN(shard, GgufFile::open(path));
    COOKILLM_RETURN_IF_ERROR(expect_split_key(shard, kSplitNo, i));
    COOKILLM_RETURN_IF_ERROR(expect_split_key(shard, kSplitCount, *count));
    if (declared_tensors) {
      COOKILLM_RETURN_IF_ERROR(expect_split_key(shard, kSplitTensors, *declared_tensors));
    }
    result.shards_.push_back(std::move(shard));
  }

  for (const GgufFile& shard : result.shards_) {
    for (const GgufTensorInfo& info : shard.tensors()) {
      result.tensors_.push_back({&info, &shard});
    }
  }
  if (declared_tensors && *declared_tensors != result.tensors_.size()) {
    return Status(StatusCode::kParseError,
                  first_shard + ": split.tensors.count is " + std::to_string(*declared_tensors) +
                      " but the files hold " + std::to_string(result.tensors_.size()));
  }

  std::sort(result.tensors_.begin(), result.tensors_.end(),
            [](const GgufCheckpointTensor& a, const GgufCheckpointTensor& b) {
              return a.info->name < b.info->name;
            });
  const auto repeat =
      std::adjacent_find(result.tensors_.begin(), result.tensors_.end(),
                         [](const GgufCheckpointTensor& a, const GgufCheckpointTensor& b) {
                           return a.info->name == b.info->name;
                         });
  if (repeat != result.tensors_.end()) {
    return Status(StatusCode::kParseError, "tensor " + repeat->info->name + " is in both " +
                                               repeat->shard->path() + " and " +
                                               std::next(repeat)->shard->path());
  }
  return result;
}

GgufCheckpointTensor GgufCheckpoint::find(const std::string& name) const {
  const auto it = std::lower_bound(
      tensors_.begin(), tensors_.end(), name,
      [](const GgufCheckpointTensor& t, const std::string& key) { return t.info->name < key; });
  if (it == tensors_.end() || it->info->name != name) {
    return {};
  }
  return *it;
}

} // namespace cookillm
