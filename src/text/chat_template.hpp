#pragma once

// A checkpoint's chat template, rendered by llama.cpp's own Jinja engine (vendored unmodified in
// third_party/llama) with the variables llama-server passes it, so that a conversation becomes
// the same prompt text it does there.

#include "core/status.hpp"
#include "io/gguf.hpp"
#include "text/tokenizer.hpp"

#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace cookillm {

struct ChatRenderOptions {
  // End with the opening of the assistant's turn.
  bool add_generation_prompt = true;
  // The template's enable_thinking variable; unset leaves the template's own default. (llama-server
  // sets it true unless told otherwise; for Qwen4's template that differs from unset only when
  // reasoning_effort is "off", which the template refuses beside true.)
  std::optional<bool> enable_thinking;
  // Empty, or the level llama.cpp hands the template (for example "high"). A reasoning_effort
  // among the extra variables comes first.
  std::string reasoning_effort;
  // A JSON object whose keys become template variables beside the others (chat_template_kwargs).
  std::string extra_variables_json = "{}";
};

class ChatTemplate {
public:
  ChatTemplate(ChatTemplate&&) noexcept;
  ChatTemplate& operator=(ChatTemplate&&) noexcept;
  ~ChatTemplate();

  // `source` compiled. `bos_text` and `eos_text` are the template's bos_token and eos_token.
  // kInvalidArgument when the source does not parse.
  static Result<ChatTemplate> parse(std::string source, std::string bos_text, std::string eos_text);

  // The tokenizer.chat_template of `file`, with `tokenizer`'s start and end tokens. kNotFound
  // when the checkpoint has none.
  static Result<ChatTemplate> from_checkpoint(const GgufFile& file, const Tokenizer& tokenizer);

  // The prompt text for `messages_json`, an OpenAI-style array of messages. Message content
  // is first brought to the form the template reads, as llama.cpp does: text parts joined when
  // the template reads only strings, a string wrapped as a text part when it reads only parts.
  // kInvalidArgument for malformed messages or a template that fails on them.
  Result<std::string> render(std::string_view messages_json,
                             const ChatRenderOptions& options) const;

  const std::string& source() const;

private:
  struct Impl;
  explicit ChatTemplate(std::unique_ptr<Impl> impl);

  std::unique_ptr<Impl> impl_;
};

} // namespace cookillm
