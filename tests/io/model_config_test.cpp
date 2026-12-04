#include "io/model_config.hpp"
#include "support/temp_dir.hpp"

#include <string>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

using json = nlohmann::json;
using testing::TempDir;

// The shape of the Qwen3.8-27B config on the box, cut down to 8 layers.
json qwen_like_config() {
  return json::parse(R"({
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "model_type": "qwen3_5",
    "text_config": {
      "model_type": "qwen3_5_text",
      "num_hidden_layers": 8,
      "hidden_size": 5120,
      "intermediate_size": 17408,
      "vocab_size": 248320,
      "rms_norm_eps": 1e-06,
      "tie_word_embeddings": false,
      "max_position_embeddings": 262144,
      "num_attention_heads": 24,
      "num_key_value_heads": 4,
      "head_dim": 256,
      "attn_output_gate": true,
      "linear_num_key_heads": 16,
      "linear_num_value_heads": 48,
      "linear_key_head_dim": 128,
      "linear_value_head_dim": 128,
      "linear_conv_kernel_dim": 4,
      "full_attention_interval": 4,
      "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention",
                      "linear_attention", "linear_attention", "linear_attention", "full_attention"],
      "mtp_num_hidden_layers": 1,
      "partial_rotary_factor": 0.25,
      "rope_parameters": {
        "mrope_interleaved": true,
        "mrope_section": [11, 11, 10],
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000,
        "rope_type": "default"
      }
    },
    "quantization_config": {
      "quant_method": "compressed-tensors",
      "format": "pack-quantized",
      "ignore": ["model.visual.blocks.0.attn.qkv", "model.language_model.layers.0.linear_attn.in_proj_a"],
      "config_groups": {
        "group_1": {"format": "pack-quantized", "targets": ["re:.*lm_head$"],
                    "weights": {"num_bits": 8, "group_size": 128, "symmetric": true,
                                "type": "int", "strategy": "group"}},
        "group_0": {"format": "pack-quantized", "targets": ["Linear"],
                    "weights": {"num_bits": 4, "group_size": 128, "symmetric": true,
                                "type": "int", "strategy": "group", "actorder": null}}
      }
    }
  })");
}

TEST(ModelConfig, ParsesTheQwenHybridLayout) {
  auto parsed = parse_model_config(qwen_like_config());
  ASSERT_TRUE(parsed.is_ok()) << parsed.status().to_string();
  const ModelConfig& c = parsed.value();
  EXPECT_EQ(c.architectures.at(0), "Qwen3_5ForConditionalGeneration");
  const TextConfig& t = c.text;
  EXPECT_EQ(t.num_hidden_layers, 8);
  EXPECT_EQ(t.hidden_size, 5120);
  EXPECT_EQ(t.intermediate_size, 17408);
  EXPECT_EQ(t.vocab_size, 248320);
  EXPECT_DOUBLE_EQ(t.rms_norm_eps, 1e-6);
  EXPECT_EQ(t.num_attention_heads, 24);
  EXPECT_EQ(t.num_key_value_heads, 4);
  EXPECT_EQ(t.head_dim, 256);
  EXPECT_TRUE(t.attn_output_gate);
  EXPECT_EQ(t.linear_num_key_heads, 16);
  EXPECT_EQ(t.linear_num_value_heads, 48);
  EXPECT_EQ(t.linear_conv_kernel_dim, 4);
  EXPECT_EQ(t.mtp_num_hidden_layers, 1);

  ASSERT_EQ(t.layer_types.size(), 8u);
  EXPECT_EQ(t.layer_types[2], LayerType::kLinearAttention);
  EXPECT_EQ(t.layer_types[3], LayerType::kFullAttention);
  EXPECT_EQ(t.layer_types[7], LayerType::kFullAttention);

  EXPECT_DOUBLE_EQ(t.rope.theta, 1e7);
  EXPECT_DOUBLE_EQ(t.rope.partial_rotary_factor, 0.25);
  EXPECT_EQ(t.rotary_dim(), 64);
  EXPECT_EQ(t.rope.mrope_section, (std::vector<int>{11, 11, 10}));
  EXPECT_TRUE(t.rope.mrope_interleaved);
}

TEST(ModelConfig, ParsesQuantizationGroupsSortedByName) {
  const ModelConfig c = parse_model_config(qwen_like_config()).value();
  ASSERT_TRUE(c.quantization.has_value());
  const QuantizationConfig& q = *c.quantization;
  EXPECT_EQ(q.quant_method, "compressed-tensors");
  EXPECT_EQ(q.ignore.size(), 2u);
  ASSERT_EQ(q.groups.size(), 2u);
  EXPECT_EQ(q.groups[0].name, "group_0");
  EXPECT_EQ(q.groups[0].num_bits, 4);
  EXPECT_EQ(q.groups[0].group_size, 128);
  EXPECT_TRUE(q.groups[0].symmetric);
  EXPECT_EQ(q.groups[0].targets, (std::vector<std::string>{"Linear"}));
  EXPECT_EQ(q.groups[1].num_bits, 8);
  EXPECT_EQ(q.groups[1].targets.at(0), "re:.*lm_head$");
}

TEST(ModelConfig, DerivesLayerTypesFromTheInterval) {
  json config = qwen_like_config();
  config["text_config"].erase("layer_types");
  const ModelConfig c = parse_model_config(config).value();
  ASSERT_EQ(c.text.layer_types.size(), 8u);
  EXPECT_EQ(c.text.layer_types[0], LayerType::kLinearAttention);
  EXPECT_EQ(c.text.layer_types[3], LayerType::kFullAttention);
}

TEST(ModelConfig, ReadsAFlatConfigAndLegacyRopeFields) {
  json config = qwen_like_config()["text_config"];
  config.erase("rope_parameters");
  config["rope_theta"] = 5000000;
  auto parsed = parse_model_config(config);
  ASSERT_TRUE(parsed.is_ok()) << parsed.status().to_string();
  EXPECT_DOUBLE_EQ(parsed.value().text.rope.theta, 5e6);
  EXPECT_EQ(parsed.value().text.rotary_dim(), 64);
  EXPECT_TRUE(parsed.value().text.rope.mrope_section.empty());
  EXPECT_FALSE(parsed.value().quantization.has_value());
}

void expect_error(const json& config, const std::string& fragment) {
  const auto parsed = parse_model_config(config);
  ASSERT_FALSE(parsed.is_ok());
  EXPECT_EQ(parsed.status().code(), StatusCode::kParseError);
  EXPECT_NE(parsed.status().message().find(fragment), std::string::npos)
      << parsed.status().message();
}

TEST(ModelConfig, RejectsMissingAndMistypedFields) {
  json missing = qwen_like_config();
  missing["text_config"].erase("hidden_size");
  expect_error(missing, "hidden_size is missing");

  json mistyped = qwen_like_config();
  mistyped["text_config"]["head_dim"] = "256";
  expect_error(mistyped, "head_dim is not an integer");

  json zero = qwen_like_config();
  zero["text_config"]["vocab_size"] = 0;
  expect_error(zero, "vocab_size must be positive");
}

TEST(ModelConfig, RejectsContradictions) {
  json pattern = qwen_like_config();
  pattern["text_config"]["full_attention_interval"] = 2;
  expect_error(pattern, "disagrees with full_attention_interval");

  json count = qwen_like_config();
  count["text_config"]["layer_types"].erase(0);
  expect_error(count, "one type per layer");

  json unknown = qwen_like_config();
  unknown["text_config"]["layer_types"][0] = "sliding_attention";
  expect_error(unknown, "unknown entry");

  json heads = qwen_like_config();
  heads["text_config"]["num_key_value_heads"] = 5;
  expect_error(heads, "multiple of num_key_value_heads");

  json mrope = qwen_like_config();
  mrope["text_config"]["rope_parameters"]["mrope_section"] = json::array({16, 16, 16});
  expect_error(mrope, "covers 96 dims but the rotary dim is 64");

  json none = qwen_like_config();
  none["text_config"].erase("layer_types");
  none["text_config"].erase("full_attention_interval");
  expect_error(none, "layer_types is missing");
}

TEST(ModelConfig, ErrorsNameTheFileWhenLoadingFromDisk) {
  TempDir dir;
  json config = qwen_like_config();
  config["text_config"].erase("vocab_size");
  dir.write("config.json", config.dump());
  const auto loaded = load_model_config(dir.path());
  ASSERT_FALSE(loaded.is_ok());
  EXPECT_NE(loaded.status().message().find("config.json"), std::string::npos);
  EXPECT_NE(loaded.status().message().find("vocab_size"), std::string::npos);

  dir.write("config.json", qwen_like_config().dump());
  EXPECT_TRUE(load_model_config(dir.path()).is_ok());
  EXPECT_EQ(load_model_config(dir.file("nowhere")).status().code(), StatusCode::kIoError);
}

} // namespace
} // namespace cookillm
