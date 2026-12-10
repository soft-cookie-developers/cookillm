#pragma once

// A checkpoint's tokenizer, as llama.cpp reads and runs it: its vocabulary code is vendored
// unmodified (third_party/llama), so token ids match llama.cpp's for the same text.

#include "core/status.hpp"
#include "io/gguf.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

struct llama_vocab;

namespace cookillm {

class Tokenizer {
public:
  Tokenizer(Tokenizer&&) noexcept;
  Tokenizer& operator=(Tokenizer&&) noexcept;
  ~Tokenizer();

  // The vocabulary in `file`'s metadata (a checkpoint's first shard). kInvalidArgument when
  // llama.cpp rejects it.
  static Result<Tokenizer> load(const GgufFile& file);

  // The ids of `text`. `add_special` adds the start and end tokens the vocabulary asks for;
  // `parse_special` reads special-token text (such as "<|im_start|>") as those tokens rather
  // than as plain characters.
  Result<std::vector<std::int32_t>> encode(std::string_view text, bool add_special,
                                           bool parse_special) const;

  // The text of `ids`. `render_special` writes special tokens out as their text.
  Result<std::string> decode(std::span<const std::int32_t> ids, bool render_special) const;

  // The bytes one token adds to the text, which may end partway through a UTF-8 character.
  Result<std::string> piece(std::int32_t id, bool render_special) const;

  // Whether `id` ends a generation (end of sequence, end of turn and the like).
  bool ends_generation(std::int32_t id) const;

  std::int32_t vocab_size() const;
  // The texts of the start and end tokens, as the chat template sees them; empty when absent.
  std::string bos_text() const;
  std::string eos_text() const;

private:
  explicit Tokenizer(std::unique_ptr<llama_vocab> vocab);

  std::unique_ptr<llama_vocab> vocab_;
};

} // namespace cookillm
