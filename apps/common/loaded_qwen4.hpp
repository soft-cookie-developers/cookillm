#pragma once

// A Qwen4 model loaded from its GGUF checkpoint onto a backend, with everything that must outlive
// it.

#include "core/backend.hpp"
#include "core/device_arena.hpp"
#include "core/status.hpp"
#include "device.hpp"
#include "io/gguf_checkpoint.hpp"
#include "model/qwen4/model.hpp"

#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace cookillm::apps {

// Members are destroyed in reverse order, so the weights go before the backend that holds their
// allocator. The n-gram table stays in the checkpoint's mapping.
struct LoadedQwen4 {
  GgufCheckpoint checkpoint;
  std::unique_ptr<Backend> backend;
  std::optional<DeviceArena> weights;
  qwen4::Model model;
  double load_seconds = 0.0;
};

// Opens `first_shard` and the shards named after it, and loads the model. Held by pointer: the
// model points into the weights arena and the checkpoint's mapping.
Result<std::unique_ptr<LoadedQwen4>> load_qwen4(const std::string& first_shard,
                                                DeviceChoice device);

// The attention cache format a --kv flag names: f16 or q4_0.
Result<qwen4::KvFormat> parse_kv_format(std::string_view text);

} // namespace cookillm::apps
