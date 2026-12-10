#pragma once

// A Qwen4 model loaded from its GGUF checkpoint onto a backend, with everything that must outlive
// it.

#include "core/backend.hpp"
#include "core/device_arena.hpp"
#include "core/status.hpp"
#include "device.hpp"
#include "io/gguf_checkpoint.hpp"
#include "model/qwen4/model.hpp"
#include "model/qwen4/mtp.hpp"
#include "runtime/qwen4_session.hpp"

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
  // The multi-token prediction block, when asked for.
  std::optional<DeviceArena> mtp_weights;
  std::optional<qwen4::Mtp> mtp;
  double load_seconds = 0.0;
  double warm_seconds = 0.0; // reading the n-gram table into the page cache, when asked for
};

struct LoadOptions {
  // Load the multi-token prediction block too (kNotFound when the checkpoint has none).
  bool mtp = false;
  // Read the whole n-gram table into the page cache before returning, so that no step waits on
  // the disk for its rows. The table is about 41 GB.
  bool warm_ngram = false;
  // Once the weights are on the device, drop the pages of the shards they came from, from the
  // process and from the page cache (MappedFile::release). For a long-lived process: the next one
  // to load reads them from the disk again.
  bool release_weight_files = false;
};

// Opens `first_shard` and the shards named after it, and loads the model, reading the weight
// shards front to back. The shard of the n-gram table is never released, its rows being read every
// step. Held by pointer: the model points into the weights arena and the checkpoint's mapping.
Result<std::unique_ptr<LoadedQwen4>> load_qwen4(const std::string& first_shard, DeviceChoice device,
                                                const LoadOptions& options = {});

// The prompt tokens per step for `limits` when the command line names none: the largest step
// whose session fits in the device's free memory, less kRecordingReserveBytes. On a backend with no
// bound of its own, kHostStepTokens.
inline constexpr std::size_t kRecordingReserveBytes = std::size_t{384} << 20;
inline constexpr int kHostStepTokens = 512;
Result<int> default_step_tokens(LoadedQwen4& loaded, const Qwen4Limits& limits);

// The attention cache format a --kv flag names: f16 or q4_0.
Result<qwen4::KvFormat> parse_kv_format(std::string_view text);

} // namespace cookillm::apps
