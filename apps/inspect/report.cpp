#include "report.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <map>
#include <span>
#include <sstream>
#include <type_traits>
#include <variant>
#include <vector>

namespace cookillm::inspect {
namespace {

std::string file_name(const std::string& path) {
  return std::filesystem::path(path).filename().string();
}

std::string shard_file_name(const SafetensorsFile& shard) {
  return file_name(shard.path());
}

std::string fnv1a64(std::span<const std::byte> bytes) {
  std::uint64_t hash = 0xcbf29ce484222325ull;
  for (const std::byte b : bytes) {
    hash ^= std::to_integer<std::uint64_t>(b);
    hash *= 0x100000001b3ull;
  }
  char text[32];
  std::snprintf(text, sizeof(text), "fnv1a64:%016llx", static_cast<unsigned long long>(hash));
  return text;
}

std::string gguf_value_text(const GgufKeyValue& kv) {
  return std::visit(
      [&kv](const auto& value) -> std::string {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<T, bool>) {
          return value ? "true" : "false";
        } else if constexpr (std::is_integral_v<T>) {
          return std::to_string(value);
        } else if constexpr (std::is_same_v<T, std::string_view>) {
          return std::to_string(value.size()) + " " + fnv1a64(kv.encoding);
        } else if constexpr (std::is_same_v<T, GgufArray>) {
          return std::string(gguf_value_type_name(value.element_type)) + " " +
                 std::to_string(value.count) + " " + fnv1a64(kv.encoding);
        } else {
          return fnv1a64(kv.encoding);
        }
      },
      kv.value);
}

std::string ggml_dims(const std::vector<std::uint64_t>& dims) {
  std::string out = "[";
  for (std::size_t i = 0; i < dims.size(); ++i) {
    out += (i == 0 ? "" : ",") + std::to_string(dims[i]);
  }
  return out + "]";
}

std::string join(const std::vector<std::string>& items) {
  std::string out;
  for (const std::string& item : items) {
    out += out.empty() ? item : "," + item;
  }
  return out.empty() ? "-" : out;
}

std::string layer_pattern(const std::vector<LayerType>& layers) {
  std::string out;
  for (const LayerType type : layers) {
    out += type == LayerType::kFullAttention ? 'F' : 'L';
  }
  return out;
}

} // namespace

std::string config_summary(const ModelConfig& config) {
  const TextConfig& t = config.text;
  std::ostringstream out;
  out << "architectures " << join(config.architectures) << '\n'
      << "model_type " << (config.model_type.empty() ? "-" : config.model_type) << '\n'
      << "text.model_type " << (t.model_type.empty() ? "-" : t.model_type) << '\n'
      << "layers " << t.num_hidden_layers << '\n'
      << "layer_pattern " << layer_pattern(t.layer_types) << " (L linear, F full)\n"
      << "hidden_size " << t.hidden_size << '\n'
      << "intermediate_size " << t.intermediate_size << '\n'
      << "vocab_size " << t.vocab_size << '\n'
      << "rms_norm_eps " << t.rms_norm_eps << '\n'
      << "tie_word_embeddings " << (t.tie_word_embeddings ? "true" : "false") << '\n'
      << "max_position_embeddings " << t.max_position_embeddings << '\n'
      << "attention heads " << t.num_attention_heads << " kv_heads " << t.num_key_value_heads
      << " head_dim " << t.head_dim << " output_gate " << (t.attn_output_gate ? "true" : "false")
      << '\n'
      << "linear_attention key_heads " << t.linear_num_key_heads << " value_heads "
      << t.linear_num_value_heads << " key_dim " << t.linear_key_head_dim << " value_dim "
      << t.linear_value_head_dim << " conv_kernel " << t.linear_conv_kernel_dim << '\n'
      << "rope theta " << t.rope.theta << " partial_rotary_factor " << t.rope.partial_rotary_factor
      << " rotary_dim " << t.rotary_dim() << " mrope_section ";
  for (std::size_t i = 0; i < t.rope.mrope_section.size(); ++i) {
    out << (i == 0 ? "" : ",") << t.rope.mrope_section[i];
  }
  out << (t.rope.mrope_section.empty() ? "-" : "") << " interleaved "
      << (t.rope.mrope_interleaved ? "true" : "false") << '\n'
      << "mtp_layers " << t.mtp_num_hidden_layers << '\n';

  if (!config.quantization) {
    out << "quantization none\n";
    return out.str();
  }
  const QuantizationConfig& q = *config.quantization;
  out << "quantization " << (q.quant_method.empty() ? "-" : q.quant_method) << " format "
      << (q.format.empty() ? "-" : q.format) << " ignore_entries " << q.ignore.size() << '\n';
  for (const QuantGroup& g : q.groups) {
    out << "quant_group " << g.name << " bits " << g.num_bits << " group_size " << g.group_size
        << " symmetric " << (g.symmetric ? "true" : "false") << " type "
        << (g.type.empty() ? "-" : g.type) << " strategy "
        << (g.strategy.empty() ? "-" : g.strategy) << " targets " << join(g.targets) << '\n';
  }
  return out.str();
}

std::string tensor_listing(const ShardedCheckpoint& checkpoint) {
  std::ostringstream out;
  for (const CheckpointTensor& t : checkpoint.tensors()) {
    out << "tensor " << t.info->name << ' ' << dtype_name(t.info->dtype) << ' '
        << t.info->shape.to_string() << ' ' << shard_file_name(*t.shard) << ' '
        << t.shard->data_offset() + t.info->data_begin << ' ' << t.info->nbytes() << '\n';
  }

  for (const SafetensorsFile& shard : checkpoint.shards()) {
    std::uint64_t data = 0;
    for (const TensorInfo& info : shard.tensors()) {
      data += info.nbytes();
    }
    out << "shard " << shard_file_name(shard) << " size " << shard.file_size() << " header "
        << shard.header_size() << " tensors " << shard.tensors().size() << " data " << data << '\n';
  }

  struct Totals {
    std::uint64_t count = 0;
    std::uint64_t bytes = 0;
  };
  std::map<std::string, Totals> by_dtype;
  Totals total;
  for (const CheckpointTensor& t : checkpoint.tensors()) {
    Totals& d = by_dtype[std::string(dtype_name(t.info->dtype))];
    d.count += 1;
    d.bytes += t.info->nbytes();
    total.count += 1;
    total.bytes += t.info->nbytes();
  }
  for (const auto& [name, totals] : by_dtype) {
    out << "dtype " << name << " count " << totals.count << " bytes " << totals.bytes << '\n';
  }
  out << "total count " << total.count << " bytes " << total.bytes << '\n';
  return out.str();
}

std::string gguf_listing(const GgufCheckpoint& checkpoint) {
  std::ostringstream out;
  for (const GgufCheckpointTensor& t : checkpoint.tensors()) {
    out << "tensor " << t.info->name << ' ' << ggml_type_name(t.info->type) << ' '
        << ggml_dims(t.info->dims) << ' ' << file_name(t.shard->path()) << ' '
        << t.shard->data_offset() + t.info->offset << ' ' << t.info->nbytes << '\n';
  }

  for (const GgufFile& shard : checkpoint.shards()) {
    for (const GgufKeyValue& kv : shard.metadata()) {
      out << "kv " << file_name(shard.path()) << ' ' << kv.key << ' '
          << gguf_value_type_name(gguf_value_type(kv.value)) << ' ' << gguf_value_text(kv) << '\n';
    }
  }

  for (const GgufFile& shard : checkpoint.shards()) {
    std::uint64_t data = 0;
    for (const GgufTensorInfo& info : shard.tensors()) {
      data += info.nbytes;
    }
    out << "shard " << file_name(shard.path()) << " size " << shard.file_size() << " version "
        << shard.version() << " alignment " << shard.alignment() << " kv "
        << shard.metadata().size() << " tensors " << shard.tensors().size() << " data_offset "
        << shard.data_offset() << " data " << data << '\n';
  }

  struct Totals {
    std::uint64_t count = 0;
    std::uint64_t bytes = 0;
  };
  std::map<std::string, Totals> by_type;
  Totals total;
  for (const GgufCheckpointTensor& t : checkpoint.tensors()) {
    Totals& d = by_type[std::string(ggml_type_name(t.info->type))];
    d.count += 1;
    d.bytes += t.info->nbytes;
    total.count += 1;
    total.bytes += t.info->nbytes;
  }
  for (const auto& [name, totals] : by_type) {
    out << "type " << name << " count " << totals.count << " bytes " << totals.bytes << '\n';
  }
  out << "total count " << total.count << " bytes " << total.bytes << '\n';
  return out.str();
}

} // namespace cookillm::inspect
