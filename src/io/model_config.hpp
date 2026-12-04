#pragma once

// The parts of a Hugging Face config.json this engine needs, for the Qwen3.5/3.8 hybrid family:
// Gated DeltaNet (linear attention) layers interleaved with full attention layers, plus the
// compressed-tensors quantization groups.

#include "core/status.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace cookillm {

enum class LayerType { kLinearAttention, kFullAttention };

const char* layer_type_name(LayerType type);

struct RopeConfig {
  double theta = 0.0;
  double partial_rotary_factor = 1.0;
  // Rotary pairs per position axis (temporal, height, width). Sums to rotary_dim / 2.
  std::vector<int> mrope_section;
  bool mrope_interleaved = false;
};

struct TextConfig {
  std::string model_type;
  int num_hidden_layers = 0;
  int hidden_size = 0;
  int intermediate_size = 0;
  int vocab_size = 0;
  double rms_norm_eps = 0.0;
  bool tie_word_embeddings = false;
  int max_position_embeddings = 0;

  // Full attention.
  int num_attention_heads = 0;
  int num_key_value_heads = 0;
  int head_dim = 0;
  bool attn_output_gate = false;

  // Gated DeltaNet.
  int linear_num_key_heads = 0;
  int linear_num_value_heads = 0;
  int linear_key_head_dim = 0;
  int linear_value_head_dim = 0;
  int linear_conv_kernel_dim = 0;

  // One entry per layer. From layer_types when present, otherwise derived from
  // full_attention_interval (every interval-th layer is full attention).
  std::vector<LayerType> layer_types;
  int full_attention_interval = 0;

  int mtp_num_hidden_layers = 0;

  RopeConfig rope;

  // head_dim * partial_rotary_factor.
  int rotary_dim() const;
};

struct QuantGroup {
  std::string name; // the key in config_groups, for example "group_0"
  int num_bits = 0;
  int group_size = 0;
  bool symmetric = false;
  std::string type;     // "int" or "float"
  std::string strategy; // "group", "channel", ...
  std::string format;   // "pack-quantized", ...
  // "Linear" (module class) or "re:<regex>" (module name pattern).
  std::vector<std::string> targets;
};

struct QuantizationConfig {
  std::string quant_method; // "compressed-tensors"
  std::string format;
  std::vector<QuantGroup> groups; // sorted by name
  std::vector<std::string> ignore;
};

struct ModelConfig {
  std::vector<std::string> architectures;
  std::string model_type;
  TextConfig text;
  std::optional<QuantizationConfig> quantization;
};

// Parses an already loaded config.json document. Multimodal configs keep the language model under
// "text_config"; flat configs keep it at the top level. Fails on missing or mistyped fields and on
// values that contradict each other (layer_types against full_attention_interval, head counts that
// do not divide, mrope sections that do not cover the rotary dims).
Result<ModelConfig> parse_model_config(const nlohmann::json& document);

// Reads and parses <model_dir>/config.json.
Result<ModelConfig> load_model_config(const std::string& model_dir);

} // namespace cookillm
