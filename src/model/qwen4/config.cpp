#include "model/qwen4/config.hpp"

#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <variant>

namespace cookillm::qwen4 {
namespace {

constexpr std::string_view kArch = "qwen4exp";

Status invalid(const std::string& what) {
  return Status(StatusCode::kInvalidArgument, "qwen4 config: " + what);
}

std::string key(std::string_view name) {
  return std::string(kArch) + "." + std::string(name);
}

Result<const GgufKeyValue*> find(const GgufFile& file, const std::string& name) {
  const GgufKeyValue* kv = file.find_metadata(name);
  if (kv == nullptr) {
    return Status(StatusCode::kNotFound, "qwen4 config: missing " + name);
  }
  return kv;
}

Result<int> get_int(const GgufFile& file, const std::string& name) {
  std::uint64_t value = 0;
  COOKILLM_ASSIGN_OR_RETURN(value, file.metadata_uint(name));
  if (value > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
    return invalid(name + " is too large");
  }
  return static_cast<int>(value);
}

Result<float> get_float(const GgufFile& file, const std::string& name) {
  const GgufKeyValue* kv = nullptr;
  COOKILLM_ASSIGN_OR_RETURN(kv, find(file, name));
  if (const auto* f = std::get_if<float>(&kv->value)) {
    return *f;
  }
  if (const auto* d = std::get_if<double>(&kv->value)) {
    return static_cast<float>(*d);
  }
  return invalid(name + " is not a float");
}

// Bytes per element of an integer or bool array, 0 for any other element type.
std::size_t integer_width(GgufValueType type) {
  switch (type) {
  case GgufValueType::kU8:
  case GgufValueType::kI8:
  case GgufValueType::kBool:
    return 1;
  case GgufValueType::kU16:
  case GgufValueType::kI16:
    return 2;
  case GgufValueType::kU32:
  case GgufValueType::kI32:
    return 4;
  case GgufValueType::kU64:
  case GgufValueType::kI64:
    return 8;
  default:
    return 0;
  }
}

bool is_signed(GgufValueType type) {
  return type == GgufValueType::kI8 || type == GgufValueType::kI16 || type == GgufValueType::kI32 ||
         type == GgufValueType::kI64;
}

// An array of non-negative integers (or bools), widened.
Result<std::vector<std::uint64_t>> get_uint_array(const GgufFile& file, const std::string& name) {
  const GgufKeyValue* kv = nullptr;
  COOKILLM_ASSIGN_OR_RETURN(kv, find(file, name));
  const auto* array = std::get_if<GgufArray>(&kv->value);
  const std::size_t width = array != nullptr ? integer_width(array->element_type) : 0;
  if (width == 0) {
    return invalid(name + " is not an array of integers");
  }
  std::vector<std::uint64_t> values;
  values.reserve(static_cast<std::size_t>(array->count));
  for (std::uint64_t i = 0; i < array->count; ++i) {
    std::uint64_t raw = 0;
    std::memcpy(&raw, array->elements.data() + i * width, width);
    if (is_signed(array->element_type) && (raw >> (8 * width - 1)) != 0) {
      return invalid(name + " holds a negative value");
    }
    values.push_back(raw);
  }
  return values;
}

Status require_positive(const std::string& name, int value) {
  return value > 0 ? Status::ok() : invalid(name + " must be positive");
}

Result<NgramConfig> parse_ngram(const GgufFile& file, int layers) {
  NgramConfig ngram;
  if (file.find_metadata(key("ple.layers")) == nullptr) {
    return ngram;
  }
  std::vector<std::uint64_t> at;
  COOKILLM_ASSIGN_OR_RETURN(at, get_uint_array(file, key("ple.layers")));
  if (at.size() != 1 || at[0] >= static_cast<std::uint64_t>(layers)) {
    return invalid(key("ple.layers") + " must name one trunk layer");
  }
  ngram.layer = static_cast<int>(at[0]);
  COOKILLM_ASSIGN_OR_RETURN(ngram.ngram_size, get_int(file, key("ple.ngram_size")));
  COOKILLM_ASSIGN_OR_RETURN(ngram.heads_per_ngram, get_int(file, key("ple.heads_per_ngram")));
  COOKILLM_ASSIGN_OR_RETURN(ngram.conv_kernel, get_int(file, key("ple.conv_kernel")));
  COOKILLM_ASSIGN_OR_RETURN(ngram.head_dim, get_int(file, key("embedding_length_per_layer_input")));
  int eos = 0;
  COOKILLM_ASSIGN_OR_RETURN(eos, get_int(file, key("ple.eos_token_id")));
  ngram.eos_token = eos;
  if (ngram.ngram_size < 2) {
    return invalid(key("ple.ngram_size") + " must be at least 2");
  }
  COOKILLM_RETURN_IF_ERROR(require_positive(key("ple.heads_per_ngram"), ngram.heads_per_ngram));
  if (ngram.conv_kernel < 2) {
    return invalid(key("ple.conv_kernel") + " must be at least 2");
  }
  COOKILLM_RETURN_IF_ERROR(
      require_positive(key("embedding_length_per_layer_input"), ngram.head_dim));

  COOKILLM_ASSIGN_OR_RETURN(ngram.multipliers, get_uint_array(file, key("ple.layer_multipliers")));
  std::vector<std::uint64_t> offsets;
  COOKILLM_ASSIGN_OR_RETURN(offsets, get_uint_array(file, key("ple.head_offsets")));
  std::vector<std::uint64_t> sizes;
  COOKILLM_ASSIGN_OR_RETURN(sizes, get_uint_array(file, key("ple.head_vocab_sizes")));
  const auto heads = static_cast<std::size_t>(ngram.heads());
  if (ngram.multipliers.size() < static_cast<std::size_t>(ngram.ngram_size) ||
      offsets.size() < heads || sizes.size() < heads) {
    return invalid("the n-gram multipliers or head ranges are shorter than the n-gram shape");
  }
  ngram.multipliers.resize(static_cast<std::size_t>(ngram.ngram_size));
  for (std::size_t h = 0; h < heads; ++h) {
    constexpr std::uint64_t kMaxRow = std::numeric_limits<std::int32_t>::max();
    if (sizes[h] == 0 || offsets[h] + sizes[h] > kMaxRow) {
      return invalid("n-gram head " + std::to_string(h) + " has an empty or too large range");
    }
    ngram.head_offsets.push_back(static_cast<std::uint32_t>(offsets[h]));
    ngram.head_vocab_sizes.push_back(static_cast<std::uint32_t>(sizes[h]));
  }
  return ngram;
}

} // namespace

Result<Config> parse_config(const GgufFile& file) {
  const GgufKeyValue* arch = nullptr;
  COOKILLM_ASSIGN_OR_RETURN(arch, find(file, "general.architecture"));
  const auto* arch_name = std::get_if<std::string_view>(&arch->value);
  if (arch_name == nullptr || *arch_name != kArch) {
    return invalid("general.architecture is not " + std::string(kArch));
  }

  Config c;
  int blocks = 0;
  COOKILLM_ASSIGN_OR_RETURN(blocks, get_int(file, key("block_count")));
  int nextn = 0;
  if (file.find_metadata(key("nextn_predict_layers")) != nullptr) {
    COOKILLM_ASSIGN_OR_RETURN(nextn, get_int(file, key("nextn_predict_layers")));
  }
  c.layers = blocks - nextn;
  COOKILLM_RETURN_IF_ERROR(require_positive("trunk layer count", c.layers));
  COOKILLM_ASSIGN_OR_RETURN(c.hidden, get_int(file, key("embedding_length")));
  COOKILLM_ASSIGN_OR_RETURN(c.rms_eps, get_float(file, key("attention.layer_norm_rms_epsilon")));
  COOKILLM_ASSIGN_OR_RETURN(c.eos_token, get_int(file, "tokenizer.ggml.eos_token_id"));

  COOKILLM_ASSIGN_OR_RETURN(c.heads, get_int(file, key("attention.head_count")));
  COOKILLM_ASSIGN_OR_RETURN(c.kv_heads, get_int(file, key("attention.head_count_kv")));
  COOKILLM_ASSIGN_OR_RETURN(c.head_dim, get_int(file, key("attention.key_length")));
  int value_length = 0;
  COOKILLM_ASSIGN_OR_RETURN(value_length, get_int(file, key("attention.value_length")));
  if (value_length != c.head_dim) {
    return invalid("attention key and value lengths differ");
  }
  COOKILLM_ASSIGN_OR_RETURN(c.rotary_dim, get_int(file, key("rope.dimension_count")));
  COOKILLM_ASSIGN_OR_RETURN(c.rope_base, get_float(file, key("rope.freq_base")));

  COOKILLM_ASSIGN_OR_RETURN(c.experts, get_int(file, key("expert_count")));
  COOKILLM_ASSIGN_OR_RETURN(c.experts_used, get_int(file, key("expert_used_count")));
  COOKILLM_ASSIGN_OR_RETURN(c.expert_ffn, get_int(file, key("expert_feed_forward_length")));
  COOKILLM_ASSIGN_OR_RETURN(c.shared_ffn, get_int(file, key("expert_shared_feed_forward_length")));

  COOKILLM_ASSIGN_OR_RETURN(c.conv_kernel, get_int(file, key("ssm.conv_kernel")));
  COOKILLM_ASSIGN_OR_RETURN(c.key_heads, get_int(file, key("ssm.group_count")));
  COOKILLM_ASSIGN_OR_RETURN(c.value_heads, get_int(file, key("ssm.time_step_rank")));
  COOKILLM_ASSIGN_OR_RETURN(c.delta_head_dim, get_int(file, key("ssm.state_size")));
  int inner = 0;
  COOKILLM_ASSIGN_OR_RETURN(inner, get_int(file, key("ssm.inner_size")));
  if (inner != c.value_width()) {
    return invalid(key("ssm.inner_size") + " is not value heads times the state size");
  }

  COOKILLM_ASSIGN_OR_RETURN(c.hc, get_int(file, key("hyper_connection.count")));
  COOKILLM_ASSIGN_OR_RETURN(c.hc_low_rank, get_int(file, key("hyper_connection.low_rank")));

  COOKILLM_ASSIGN_OR_RETURN(c.indexer_heads, get_int(file, key("attention.indexer.head_count")));
  COOKILLM_ASSIGN_OR_RETURN(c.indexer_dim, get_int(file, key("attention.indexer.key_length")));
  COOKILLM_ASSIGN_OR_RETURN(c.indexer_top_k, get_int(file, key("attention.indexer.top_k")));

  std::vector<std::uint64_t> recurrent;
  COOKILLM_ASSIGN_OR_RETURN(recurrent, get_uint_array(file, key("attention.recurrent_layers")));
  std::vector<std::uint64_t> ratios;
  COOKILLM_ASSIGN_OR_RETURN(ratios, get_uint_array(file, key("attention.compress_ratios")));
  if (recurrent.size() < static_cast<std::size_t>(c.layers) ||
      ratios.size() < static_cast<std::size_t>(c.layers)) {
    return invalid("the per-layer arrays are shorter than the layer count");
  }
  for (int il = 0; il < c.layers; ++il) {
    const bool is_recurrent = recurrent[static_cast<std::size_t>(il)] != 0;
    c.recurrent.push_back(is_recurrent);
    const auto ratio = static_cast<int>(ratios[static_cast<std::size_t>(il)]);
    if (is_recurrent) {
      continue;
    }
    if (ratio < 2 || (c.compress_ratio != 0 && ratio != c.compress_ratio)) {
      return invalid("attention layers must share one compress ratio above 1");
    }
    c.compress_ratio = ratio;
  }
  if (c.compress_ratio != 0 && c.indexer_top_k % c.compress_ratio != 0) {
    return invalid("the indexer budget is not a whole number of compressed blocks");
  }

  COOKILLM_ASSIGN_OR_RETURN(c.ngram, parse_ngram(file, c.layers));
  if (c.ngram.layer >= 0 && !c.recurrent[static_cast<std::size_t>(c.ngram.layer)]) {
    return invalid("the n-gram embedding must sit at a Gated DeltaNet layer");
  }

  for (const auto& [name, value] :
       {std::pair{"head count", c.heads}, std::pair{"kv head count", c.kv_heads},
        std::pair{"head size", c.head_dim}, std::pair{"expert count", c.experts},
        std::pair{"experts used", c.experts_used}, std::pair{"key heads", c.key_heads},
        std::pair{"hyper-connection count", c.hc}, std::pair{"low rank", c.hc_low_rank}}) {
    COOKILLM_RETURN_IF_ERROR(require_positive(name, value));
  }
  if (c.heads % c.kv_heads != 0 || c.value_heads % c.key_heads != 0) {
    return invalid("head counts do not divide");
  }
  if (c.rotary_dim <= 0 || c.rotary_dim % 2 != 0 || c.rotary_dim > c.head_dim) {
    return invalid("rope.dimension_count must be even and within the head");
  }
  if (c.experts_used > c.experts) {
    return invalid("more experts used than exist");
  }
  return c;
}

} // namespace cookillm::qwen4
