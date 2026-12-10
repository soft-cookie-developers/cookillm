#include "loaded_model.hpp"

#include <chrono>

namespace cookillm::apps {

Result<std::unique_ptr<LoadedModel>> load_model_dir(const std::string& model_dir,
                                                    DeviceChoice device) {
  auto loaded = std::make_unique<LoadedModel>();
  COOKILLM_ASSIGN_OR_RETURN(loaded->config, load_model_config(model_dir));
  COOKILLM_ASSIGN_OR_RETURN(loaded->generation, load_generation_config(model_dir));
  COOKILLM_ASSIGN_OR_RETURN(loaded->checkpoint, ShardedCheckpoint::open(model_dir));
  COOKILLM_ASSIGN_OR_RETURN(loaded->backend, make_backend(device));

  const auto start = std::chrono::steady_clock::now();
  const ModelLoadOptions options;
  ModelMemory memory;
  COOKILLM_ASSIGN_OR_RETURN(
      memory, model_memory(*loaded->backend, loaded->checkpoint, loaded->config.text, options));
  Result<DeviceArena> weights = DeviceArena::create(loaded->backend->allocator(), memory.weights);
  COOKILLM_RETURN_IF_ERROR(weights.status());
  loaded->weights.emplace(std::move(weights).value());
  {
    // Staging is only needed while loading.
    Result<DeviceArena> staging = DeviceArena::create(loaded->backend->allocator(), memory.staging);
    COOKILLM_RETURN_IF_ERROR(staging.status());
    COOKILLM_ASSIGN_OR_RETURN(loaded->model,
                              load_model(*loaded->backend, *loaded->weights, staging.value(),
                                         loaded->checkpoint, loaded->config.text, options));
  }
  loaded->load_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  return loaded;
}

double gib(std::size_t bytes) {
  return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
}

} // namespace cookillm::apps
