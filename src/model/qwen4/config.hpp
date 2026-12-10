#pragma once

// The shape of a Qwen4 (qwen4exp) checkpoint, read from its GGUF metadata: Gated DeltaNet layers
// with a full attention layer every few, a routed mixture of experts with one shared expert in
// every layer, hyper-connection residual streams, and an n-gram hash embedding added at one layer.

#include "core/status.hpp"
#include "io/gguf.hpp"

#include <cstdint>
#include <vector>

namespace cookillm::qwen4 {

struct NgramConfig {
  int layer = -1;          // the layer it is added before; -1 when the checkpoint has none
  int ngram_size = 0;      // n-grams of 2 up to this many tokens
  int heads_per_ngram = 0; // table rows gathered per n-gram length
  int conv_kernel = 0;     // taps of the dilated causal convolution
  int head_dim = 0;        // values per gathered row
  std::int32_t eos_token = 0;
  std::vector<std::uint64_t> multipliers;      // one per n-gram position
  std::vector<std::uint32_t> head_offsets;     // first table row of each head
  std::vector<std::uint32_t> head_vocab_sizes; // rows of each head

  int heads() const { return (ngram_size - 1) * heads_per_ngram; }
  int width() const { return heads() * head_dim; }
};

struct Config {
  int layers = 0; // trunk layers, without the multi-token prediction block
  int hidden = 0;
  int vocab = 0;
  float rms_eps = 0.0f;
  std::int32_t eos_token = 0; // the tokenizer's end of sequence, where generation stops

  // Full attention.
  int heads = 0;
  int kv_heads = 0;
  int head_dim = 0;
  int rotary_dim = 0;
  float rope_base = 0.0f;

  // Experts.
  int experts = 0;
  int experts_used = 0;
  int expert_ffn = 0;
  int shared_ffn = 0;

  // Gated DeltaNet.
  int conv_kernel = 0;
  int key_heads = 0;
  int value_heads = 0;
  int delta_head_dim = 0; // key and value heads have the same size

  // Hyper-connections.
  int hc = 0;
  int hc_low_rank = 0;

  // The attention indexer.
  int indexer_heads = 0;
  int indexer_dim = 0;
  int indexer_top_k = 0;
  int compress_ratio = 0;

  std::vector<bool> recurrent; // per trunk layer: Gated DeltaNet, or full attention

  NgramConfig ngram;

  int conv_channels() const {
    return 2 * key_heads * delta_head_dim + value_heads * delta_head_dim;
  }
  int value_width() const { return value_heads * delta_head_dim; }
};

// Reads the qwen4exp metadata of `file` (the first file of a split checkpoint). Fails on a
// missing key, on another architecture, and on values the decode path cannot run, naming the key.
Result<Config> parse_config(const GgufFile& file);

} // namespace cookillm::qwen4
