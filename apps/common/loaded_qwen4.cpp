#include "loaded_qwen4.hpp"

#include <chrono>
#include <string>

namespace cookillm::apps {

Result<std::unique_ptr<LoadedQwen4>> load_qwen4(const std::string& first_shard,
                                                DeviceChoice device) {
  auto loaded = std::make_unique<LoadedQwen4>();
  COOKILLM_ASSIGN_OR_RETURN(loaded->checkpoint, GgufCheckpoint::open(first_shard));
  qwen4::Config config;
  COOKILLM_ASSIGN_OR_RETURN(config, qwen4::parse_config(loaded->checkpoint.shards().front()));
  COOKILLM_ASSIGN_OR_RETURN(loaded->backend, make_backend(device));

  const auto start = std::chrono::steady_clock::now();
  std::size_t bytes = 0;
  COOKILLM_ASSIGN_OR_RETURN(bytes, qwen4::model_weight_bytes(loaded->checkpoint, config));
  Result<DeviceArena> weights = DeviceArena::create(loaded->backend->allocator(), bytes);
  COOKILLM_RETURN_IF_ERROR(weights.status());
  loaded->weights.emplace(std::move(weights).value());
  COOKILLM_ASSIGN_OR_RETURN(loaded->model, qwen4::load_model(*loaded->backend, *loaded->weights,
                                                             loaded->checkpoint, config));
  loaded->load_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  return loaded;
}

Result<int> default_step_tokens(LoadedQwen4& loaded, const Qwen4Limits& limits) {
  std::optional<std::size_t> free;
  COOKILLM_ASSIGN_OR_RETURN(free, loaded.backend->free_memory());
  if (!free) {
    return kHostStepTokens;
  }
  // The reserve covers what the session's own byte count leaves out: the recorded CUDA graphs of
  // the step shapes and the libraries' workspaces. At 262K in steps of 2048 those took about
  // 120 MiB above memory_bytes, the run's peak leaving about 380 MiB free.
  if (*free <= kRecordingReserveBytes) {
    return Status(StatusCode::kOutOfMemory,
                  std::to_string(*free >> 20) + " MiB free leaves no room for a session");
  }
  return Qwen4Session::fitting_step_tokens(*loaded.backend, loaded.model, limits,
                                           *free - kRecordingReserveBytes);
}

Result<qwen4::KvFormat> parse_kv_format(std::string_view text) {
  if (text == "f16") {
    return qwen4::KvFormat::kF16;
  }
  if (text == "q4_0") {
    return qwen4::KvFormat::kQ4_0;
  }
  return Status(StatusCode::kInvalidArgument,
                "cache format \"" + std::string(text) + "\" is not f16 or q4_0");
}

} // namespace cookillm::apps
