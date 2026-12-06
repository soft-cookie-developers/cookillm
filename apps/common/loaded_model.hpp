#pragma once

// A model loaded from its directory onto a backend, with everything that must outlive it.

#include "core/backend.hpp"
#include "core/device_arena.hpp"
#include "core/status.hpp"
#include "device.hpp"
#include "io/checkpoint.hpp"
#include "io/generation_config.hpp"
#include "io/model_config.hpp"
#include "model/model.hpp"

#include <memory>
#include <optional>
#include <string>

namespace cookillm::apps {

// Members are destroyed in reverse order, so the weights go before the backend that holds their
// allocator.
struct LoadedModel {
  ModelConfig config;
  GenerationConfig generation;
  ShardedCheckpoint checkpoint;
  std::unique_ptr<Backend> backend;
  std::optional<DeviceArena> weights;
  Model model;
  double load_seconds = 0.0;
};

// Loads every layer, the final norm and the head. Held by pointer: the model points into the
// weights arena, which allocates from the backend.
Result<std::unique_ptr<LoadedModel>> load_model_dir(const std::string& model_dir,
                                                    DeviceChoice device);

double gib(std::size_t bytes);

} // namespace cookillm::apps
