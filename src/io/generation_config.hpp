#pragma once

// The parts of a Hugging Face generation_config.json this engine reads.

#include "core/status.hpp"

#include <cstdint>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace cookillm {

struct GenerationConfig {
  // The tokens that end generation. eos_token_id may be one id or a list; absent gives none.
  std::vector<std::int32_t> eos_token_ids;
};

Result<GenerationConfig> parse_generation_config(const nlohmann::json& document);

// Reads <model_dir>/generation_config.json.
Result<GenerationConfig> load_generation_config(const std::string& model_dir);

} // namespace cookillm
