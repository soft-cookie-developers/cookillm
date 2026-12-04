#include "io/model_config.hpp"

#include "io/json_file.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

namespace cookillm {
namespace {

using json = nlohmann::json;

Status field_error(const std::string& field, const std::string& problem) {
  return Status(StatusCode::kParseError, field + " " + problem);
}

const json* find_field(const json& object, const std::string& field) {
  const auto it = object.find(field);
  return it == object.end() || it->is_null() ? nullptr : &*it;
}

Result<int> required_int(const json& object, const std::string& field) {
  const json* value = find_field(object, field);
  if (value == nullptr) {
    return field_error(field, "is missing");
  }
  if (!value->is_number_integer()) {
    return field_error(field, "is not an integer");
  }
  const auto v = value->get<std::int64_t>();
  if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) {
    return field_error(field, "is out of range");
  }
  return static_cast<int>(v);
}

Result<int> required_positive_int(const json& object, const std::string& field) {
  int value = 0;
  COOKILLM_ASSIGN_OR_RETURN(value, required_int(object, field));
  if (value <= 0) {
    return field_error(field, "must be positive");
  }
  return value;
}

Result<int> optional_int(const json& object, const std::string& field, int fallback) {
  if (find_field(object, field) == nullptr) {
    return fallback;
  }
  return required_int(object, field);
}

Result<double> required_number(const json& object, const std::string& field) {
  const json* value = find_field(object, field);
  if (value == nullptr) {
    return field_error(field, "is missing");
  }
  if (!value->is_number()) {
    return field_error(field, "is not a number");
  }
  return value->get<double>();
}

Result<bool> optional_bool(const json& object, const std::string& field, bool fallback) {
  const json* value = find_field(object, field);
  if (value == nullptr) {
    return fallback;
  }
  if (!value->is_boolean()) {
    return field_error(field, "is not a boolean");
  }
  return value->get<bool>();
}

Result<std::string> optional_string(const json& object, const std::string& field) {
  const json* value = find_field(object, field);
  if (value == nullptr) {
    return std::string();
  }
  if (!value->is_string()) {
    return field_error(field, "is not a string");
  }
  return value->get<std::string>();
}

Result<std::vector<std::string>> optional_string_list(const json& object,
                                                      const std::string& field) {
  std::vector<std::string> out;
  const json* value = find_field(object, field);
  if (value == nullptr) {
    return out;
  }
  if (!value->is_array()) {
    return field_error(field, "is not an array");
  }
  for (const json& item : *value) {
    if (!item.is_string()) {
      return field_error(field, "has a non-string entry");
    }
    out.push_back(item.get<std::string>());
  }
  return out;
}

// Newer configs nest rope settings under "rope_parameters"; older ones keep rope_theta and
// partial_rotary_factor at the top level and mrope settings under "rope_scaling".
Result<RopeConfig> parse_rope(const json& text) {
  const json* params = find_field(text, "rope_parameters");
  if (params == nullptr) {
    params = find_field(text, "rope_scaling");
  }
  if (params != nullptr && !params->is_object()) {
    return field_error("rope_parameters", "is not an object");
  }
  const json empty = json::object();
  const json& p = params != nullptr ? *params : empty;

  RopeConfig rope;
  const json& theta_owner = find_field(p, "rope_theta") != nullptr ? p : text;
  COOKILLM_ASSIGN_OR_RETURN(rope.theta, required_number(theta_owner, "rope_theta"));

  const json& factor_owner = find_field(p, "partial_rotary_factor") != nullptr ? p : text;
  if (find_field(factor_owner, "partial_rotary_factor") != nullptr) {
    COOKILLM_ASSIGN_OR_RETURN(rope.partial_rotary_factor,
                              required_number(factor_owner, "partial_rotary_factor"));
  }
  if (!(rope.partial_rotary_factor > 0.0 && rope.partial_rotary_factor <= 1.0)) {
    return field_error("partial_rotary_factor", "must be in (0, 1]");
  }

  if (const json* sections = find_field(p, "mrope_section"); sections != nullptr) {
    if (!sections->is_array()) {
      return field_error("mrope_section", "is not an array");
    }
    for (const json& section : *sections) {
      if (!section.is_number_integer() || section.get<std::int64_t>() <= 0) {
        return field_error("mrope_section", "must hold positive integers");
      }
      rope.mrope_section.push_back(section.get<int>());
    }
  }
  COOKILLM_ASSIGN_OR_RETURN(rope.mrope_interleaved, optional_bool(p, "mrope_interleaved", false));
  return rope;
}

Result<std::vector<LayerType>> parse_layer_types(const json& text, int num_layers, int interval) {
  std::vector<LayerType> from_interval;
  if (interval > 0) {
    for (int i = 0; i < num_layers; ++i) {
      from_interval.push_back((i + 1) % interval == 0 ? LayerType::kFullAttention
                                                      : LayerType::kLinearAttention);
    }
  }

  const json* listed = find_field(text, "layer_types");
  if (listed == nullptr) {
    if (interval <= 0) {
      return field_error("layer_types", "is missing and full_attention_interval is not set");
    }
    return from_interval;
  }
  if (!listed->is_array() || listed->size() != static_cast<std::size_t>(num_layers)) {
    return field_error("layer_types",
                       "must list one type per layer (" + std::to_string(num_layers) + ")");
  }
  std::vector<LayerType> types;
  for (const json& entry : *listed) {
    const std::string name = entry.is_string() ? entry.get<std::string>() : std::string();
    if (name == "linear_attention") {
      types.push_back(LayerType::kLinearAttention);
    } else if (name == "full_attention") {
      types.push_back(LayerType::kFullAttention);
    } else {
      return field_error("layer_types", "has unknown entry \"" + name + "\"");
    }
  }
  if (interval > 0 && types != from_interval) {
    return field_error("layer_types",
                       "disagrees with full_attention_interval " + std::to_string(interval));
  }
  return types;
}

Result<TextConfig> parse_text_config(const json& text) {
  TextConfig c;
  COOKILLM_ASSIGN_OR_RETURN(c.model_type, optional_string(text, "model_type"));
  COOKILLM_ASSIGN_OR_RETURN(c.num_hidden_layers, required_positive_int(text, "num_hidden_layers"));
  COOKILLM_ASSIGN_OR_RETURN(c.hidden_size, required_positive_int(text, "hidden_size"));
  COOKILLM_ASSIGN_OR_RETURN(c.intermediate_size, required_positive_int(text, "intermediate_size"));
  COOKILLM_ASSIGN_OR_RETURN(c.vocab_size, required_positive_int(text, "vocab_size"));
  COOKILLM_ASSIGN_OR_RETURN(c.rms_norm_eps, required_number(text, "rms_norm_eps"));
  COOKILLM_ASSIGN_OR_RETURN(c.tie_word_embeddings,
                            optional_bool(text, "tie_word_embeddings", false));
  COOKILLM_ASSIGN_OR_RETURN(c.max_position_embeddings,
                            required_positive_int(text, "max_position_embeddings"));

  COOKILLM_ASSIGN_OR_RETURN(c.num_attention_heads,
                            required_positive_int(text, "num_attention_heads"));
  COOKILLM_ASSIGN_OR_RETURN(c.num_key_value_heads,
                            required_positive_int(text, "num_key_value_heads"));
  COOKILLM_ASSIGN_OR_RETURN(c.head_dim, required_positive_int(text, "head_dim"));
  COOKILLM_ASSIGN_OR_RETURN(c.attn_output_gate, optional_bool(text, "attn_output_gate", false));
  if (c.num_attention_heads % c.num_key_value_heads != 0) {
    return field_error("num_attention_heads", "is not a multiple of num_key_value_heads");
  }

  COOKILLM_ASSIGN_OR_RETURN(c.linear_num_key_heads,
                            required_positive_int(text, "linear_num_key_heads"));
  COOKILLM_ASSIGN_OR_RETURN(c.linear_num_value_heads,
                            required_positive_int(text, "linear_num_value_heads"));
  COOKILLM_ASSIGN_OR_RETURN(c.linear_key_head_dim,
                            required_positive_int(text, "linear_key_head_dim"));
  COOKILLM_ASSIGN_OR_RETURN(c.linear_value_head_dim,
                            required_positive_int(text, "linear_value_head_dim"));
  COOKILLM_ASSIGN_OR_RETURN(c.linear_conv_kernel_dim,
                            required_positive_int(text, "linear_conv_kernel_dim"));
  if (c.linear_num_value_heads % c.linear_num_key_heads != 0) {
    return field_error("linear_num_value_heads", "is not a multiple of linear_num_key_heads");
  }

  COOKILLM_ASSIGN_OR_RETURN(c.full_attention_interval,
                            optional_int(text, "full_attention_interval", 0));
  if (c.full_attention_interval < 0) {
    return field_error("full_attention_interval", "is negative");
  }
  COOKILLM_ASSIGN_OR_RETURN(
      c.layer_types, parse_layer_types(text, c.num_hidden_layers, c.full_attention_interval));
  COOKILLM_ASSIGN_OR_RETURN(c.mtp_num_hidden_layers,
                            optional_int(text, "mtp_num_hidden_layers", 0));

  COOKILLM_ASSIGN_OR_RETURN(c.rope, parse_rope(text));
  const double rotary = c.head_dim * c.rope.partial_rotary_factor;
  if (rotary != std::floor(rotary) || static_cast<int>(rotary) % 2 != 0) {
    return field_error("partial_rotary_factor", "does not give an even whole number of dims");
  }
  if (!c.rope.mrope_section.empty()) {
    const int pairs = std::accumulate(c.rope.mrope_section.begin(), c.rope.mrope_section.end(), 0);
    if (pairs * 2 != c.rotary_dim()) {
      return field_error("mrope_section", "covers " + std::to_string(pairs * 2) +
                                              " dims but the rotary dim is " +
                                              std::to_string(c.rotary_dim()));
    }
  }
  return c;
}

Result<QuantGroup> parse_quant_group(const std::string& name, const json& group) {
  if (!group.is_object()) {
    return field_error("config_groups." + name, "is not an object");
  }
  QuantGroup q;
  q.name = name;
  COOKILLM_ASSIGN_OR_RETURN(q.targets, optional_string_list(group, "targets"));
  COOKILLM_ASSIGN_OR_RETURN(q.format, optional_string(group, "format"));
  const json* weights = find_field(group, "weights");
  if (weights == nullptr || !weights->is_object()) {
    return field_error("config_groups." + name + ".weights", "is missing or not an object");
  }
  COOKILLM_ASSIGN_OR_RETURN(q.num_bits, required_positive_int(*weights, "num_bits"));
  COOKILLM_ASSIGN_OR_RETURN(q.group_size, optional_int(*weights, "group_size", 0));
  COOKILLM_ASSIGN_OR_RETURN(q.symmetric, optional_bool(*weights, "symmetric", false));
  COOKILLM_ASSIGN_OR_RETURN(q.type, optional_string(*weights, "type"));
  COOKILLM_ASSIGN_OR_RETURN(q.strategy, optional_string(*weights, "strategy"));
  return q;
}

Result<QuantizationConfig> parse_quantization(const json& quant) {
  if (!quant.is_object()) {
    return field_error("quantization_config", "is not an object");
  }
  QuantizationConfig q;
  COOKILLM_ASSIGN_OR_RETURN(q.quant_method, optional_string(quant, "quant_method"));
  COOKILLM_ASSIGN_OR_RETURN(q.format, optional_string(quant, "format"));
  COOKILLM_ASSIGN_OR_RETURN(q.ignore, optional_string_list(quant, "ignore"));
  const json* groups = find_field(quant, "config_groups");
  if (groups != nullptr) {
    if (!groups->is_object()) {
      return field_error("config_groups", "is not an object");
    }
    for (const auto& [name, group] : groups->items()) {
      QuantGroup parsed;
      COOKILLM_ASSIGN_OR_RETURN(parsed, parse_quant_group(name, group));
      q.groups.push_back(std::move(parsed));
    }
  }
  std::sort(q.groups.begin(), q.groups.end(),
            [](const QuantGroup& a, const QuantGroup& b) { return a.name < b.name; });
  return q;
}

} // namespace

const char* layer_type_name(LayerType type) {
  return type == LayerType::kFullAttention ? "full_attention" : "linear_attention";
}

int TextConfig::rotary_dim() const {
  return static_cast<int>(head_dim * rope.partial_rotary_factor);
}

Result<ModelConfig> parse_model_config(const json& document) {
  if (!document.is_object()) {
    return Status(StatusCode::kParseError, "config is not a JSON object");
  }
  ModelConfig config;
  COOKILLM_ASSIGN_OR_RETURN(config.architectures, optional_string_list(document, "architectures"));
  COOKILLM_ASSIGN_OR_RETURN(config.model_type, optional_string(document, "model_type"));

  const json* text = find_field(document, "text_config");
  if (text != nullptr && !text->is_object()) {
    return field_error("text_config", "is not an object");
  }
  Result<TextConfig> parsed = parse_text_config(text != nullptr ? *text : document);
  if (!parsed.is_ok()) {
    return parsed.status().with_context(text != nullptr ? "text_config" : "config");
  }
  config.text = std::move(parsed).value();

  if (const json* quant = find_field(document, "quantization_config"); quant != nullptr) {
    Result<QuantizationConfig> q = parse_quantization(*quant);
    if (!q.is_ok()) {
      return q.status().with_context("quantization_config");
    }
    config.quantization = std::move(q).value();
  }
  return config;
}

Result<ModelConfig> load_model_config(const std::string& model_dir) {
  const std::string path = model_dir + "/config.json";
  json document;
  COOKILLM_ASSIGN_OR_RETURN(document, read_json_file(path));
  Result<ModelConfig> config = parse_model_config(document);
  if (!config.is_ok()) {
    return config.status().with_context(path);
  }
  return config;
}

} // namespace cookillm
