#include "text/tokenizer.hpp"

#include "llama-arch.h"
#include "llama-model-loader.h"
#include "llama-vocab.h"
#include "llama_shim.hpp"

#include <exception>
#include <utility>

namespace cookillm {
namespace {

Status rejected(std::string_view what, const std::exception& e) {
  return Status(StatusCode::kInvalidArgument, std::string(what) + ": " + e.what());
}

std::string token_text(const llama_vocab& vocab, llama_token id) {
  return id == LLAMA_TOKEN_NULL ? std::string() : vocab.token_get_text(id);
}

} // namespace

Tokenizer::Tokenizer(std::unique_ptr<llama_vocab> vocab) : vocab_(std::move(vocab)) {}
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;
Tokenizer::~Tokenizer() = default;

Result<Tokenizer> Tokenizer::load(const GgufFile& file) {
  std::vector<llama_shim::KeyValue> metadata;
  metadata.reserve(file.metadata().size());
  for (const GgufKeyValue& kv : file.metadata()) {
    metadata.push_back(
        {kv.key, static_cast<std::uint32_t>(gguf_value_type(kv.value)), kv.encoding});
  }
  const GgufKeyValue* arch = file.find_metadata("general.architecture");
  if (arch == nullptr || !std::holds_alternative<std::string_view>(arch->value)) {
    return Status(StatusCode::kInvalidArgument,
                  file.path() + ": no general.architecture string to read the vocabulary by");
  }
  try {
    llama_shim::Context context = llama_shim::make_context(metadata);
    const llm_arch arch_id =
        llm_arch_from_string(std::string(std::get<std::string_view>(arch->value)));
    llama_model_loader loader(context.get(), arch_id);
    auto vocab = std::make_unique<llama_vocab>();
    vocab->load(loader, LLM_KV(arch_id));
    return Tokenizer(std::move(vocab));
  } catch (const std::exception& e) {
    return rejected(file.path() + ": the vocabulary", e);
  }
}

Result<std::vector<std::int32_t>> Tokenizer::encode(std::string_view text, bool add_special,
                                                    bool parse_special) const {
  try {
    return vocab_->tokenize(std::string(text), add_special, parse_special);
  } catch (const std::exception& e) {
    return rejected("tokenizing", e);
  }
}

Result<std::string> Tokenizer::decode(std::span<const std::int32_t> ids,
                                      bool render_special) const {
  try {
    return vocab_->detokenize(std::vector<llama_token>(ids.begin(), ids.end()), render_special);
  } catch (const std::exception& e) {
    return rejected("detokenizing", e);
  }
}

Result<std::string> Tokenizer::piece(std::int32_t id, bool render_special) const {
  if (id < 0 || id >= vocab_size()) {
    return Status(StatusCode::kInvalidArgument,
                  "token " + std::to_string(id) + " is outside the vocabulary");
  }
  try {
    // As llama.cpp's common_token_to_piece: try a small buffer, then the size asked for.
    std::string text(16, '\0');
    int32_t n = vocab_->token_to_piece(id, text.data(), static_cast<int32_t>(text.size()), 0,
                                       render_special);
    if (n < 0) {
      text.resize(static_cast<std::size_t>(-n));
      n = vocab_->token_to_piece(id, text.data(), static_cast<int32_t>(text.size()), 0,
                                 render_special);
    }
    text.resize(static_cast<std::size_t>(n));
    return text;
  } catch (const std::exception& e) {
    return rejected("a token's text", e);
  }
}

bool Tokenizer::ends_generation(std::int32_t id) const {
  return vocab_->is_eog(id);
}

std::int32_t Tokenizer::vocab_size() const {
  return static_cast<std::int32_t>(vocab_->n_tokens());
}

std::string Tokenizer::bos_text() const {
  return token_text(*vocab_, vocab_->token_bos());
}

std::string Tokenizer::eos_text() const {
  return token_text(*vocab_, vocab_->token_eos());
}

} // namespace cookillm
