#include "io/generation_config.hpp"

#include "io/json_file.hpp"

#include <limits>

namespace cookillm {
namespace {

Result<std::int32_t> token_id(const nlohmann::json& value) {
  if (!value.is_number_integer() || value.get<std::int64_t>() < 0 ||
      value.get<std::int64_t>() > std::numeric_limits<std::int32_t>::max()) {
    return Status(StatusCode::kParseError,
                  "generation_config: eos_token_id holds " + value.dump() + ", not a token id");
  }
  return static_cast<std::int32_t>(value.get<std::int64_t>());
}

} // namespace

Result<GenerationConfig> parse_generation_config(const nlohmann::json& document) {
  GenerationConfig config;
  if (!document.is_object()) {
    return Status(StatusCode::kParseError, "generation_config: not a JSON object");
  }
  const auto eos = document.find("eos_token_id");
  if (eos == document.end() || eos->is_null()) {
    return config;
  }
  if (eos->is_array()) {
    for (const nlohmann::json& value : *eos) {
      std::int32_t id = 0;
      COOKILLM_ASSIGN_OR_RETURN(id, token_id(value));
      config.eos_token_ids.push_back(id);
    }
  } else {
    std::int32_t id = 0;
    COOKILLM_ASSIGN_OR_RETURN(id, token_id(*eos));
    config.eos_token_ids.push_back(id);
  }
  return config;
}

Result<GenerationConfig> load_generation_config(const std::string& model_dir) {
  nlohmann::json document;
  COOKILLM_ASSIGN_OR_RETURN(document, read_json_file(model_dir + "/generation_config.json"));
  return parse_generation_config(document);
}

} // namespace cookillm
