#include "text/chat_template.hpp"

#include "jinja/caps.h"
#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"
#include "jinja/value.h"
#include "json.h"

#include <exception>
#include <utility>
#include <variant>

#include <nlohmann/json.hpp>

namespace cookillm {

struct ChatTemplate::Impl {
  std::string source;
  std::string bos_text;
  std::string eos_text;
  jinja::program program;
  jinja::caps caps;
};

namespace {

using nlohmann::ordered_json;

Status rejected(std::string_view what, const std::exception& e) {
  return Status(StatusCode::kInvalidArgument, std::string(what) + ": " + e.what());
}

// Text parts joined with newlines, as llama.cpp's messages_inp_normalizer::concat_content_parts
// (common/chat.cpp) joins them; parts of other types are left out.
std::string joined_text(const ordered_json& parts) {
  std::string text;
  for (const ordered_json& part : parts) {
    if (part.value("type", "") != "text") {
      continue;
    }
    if (!text.empty()) {
      text += '\n';
    }
    text += part.value("text", "");
  }
  return text;
}

// llama.cpp's messages_inp_normalizer::normalize: content as the template can read it.
ordered_json normalized(ordered_json messages, const jinja::caps& caps) {
  const bool only_string = caps.supports_string_content && !caps.supports_typed_content;
  const bool only_typed = !caps.supports_string_content && caps.supports_typed_content;
  if ((!only_string && !only_typed) || !messages.is_array()) {
    return messages;
  }
  for (ordered_json& message : messages) {
    if (!message.is_object() || !message.contains("content")) {
      continue;
    }
    ordered_json& content = message["content"];
    if (only_typed && content.is_string()) {
      content = ordered_json::array({{{"type", "text"}, {"text", content.get<std::string>()}}});
    } else if (only_string && content.is_array()) {
      content = joined_text(content);
    }
  }
  return messages;
}

} // namespace

ChatTemplate::ChatTemplate(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
ChatTemplate::ChatTemplate(ChatTemplate&&) noexcept = default;
ChatTemplate& ChatTemplate::operator=(ChatTemplate&&) noexcept = default;
ChatTemplate::~ChatTemplate() = default;

Result<ChatTemplate> ChatTemplate::parse(std::string source, std::string bos_text,
                                         std::string eos_text) {
  try {
    auto impl = std::make_unique<Impl>();
    jinja::lexer lexer;
    jinja::lexer_result lexed = lexer.tokenize(source);
    impl->program = jinja::parse_from_tokens(lexed);
    impl->source = std::move(lexed.source);
    impl->bos_text = std::move(bos_text);
    impl->eos_text = std::move(eos_text);
    impl->caps = jinja::caps_get(impl->program);
    return ChatTemplate(std::move(impl));
  } catch (const std::exception& e) {
    return rejected("the chat template", e);
  }
}

Result<ChatTemplate> ChatTemplate::from_checkpoint(const GgufFile& file,
                                                   const Tokenizer& tokenizer) {
  const GgufKeyValue* kv = file.find_metadata("tokenizer.chat_template");
  if (kv == nullptr || !std::holds_alternative<std::string_view>(kv->value)) {
    return Status(StatusCode::kNotFound, file.path() + " has no tokenizer.chat_template");
  }
  return parse(std::string(std::get<std::string_view>(kv->value)), tokenizer.bos_text(),
               tokenizer.eos_text());
}

Result<std::string> ChatTemplate::render(std::string_view messages_json,
                                         const ChatRenderOptions& options) const {
  ordered_json messages;
  ordered_json extra;
  try {
    messages = normalized(ordered_json::parse(messages_json), impl_->caps);
    extra = ordered_json::parse(options.extra_variables_json);
  } catch (const std::exception& e) {
    return rejected("the messages", e);
  }
  if (!messages.is_array() || !extra.is_object()) {
    return Status(StatusCode::kInvalidArgument,
                  "chat template: the messages must be an array and the variables an object");
  }
  // The variables of llama.cpp's common_chat_template_direct_apply_impl (common/chat.cpp), in
  // its order: extra variables over the defaults, then the generation prompt.
  ordered_json variables = {
      {"messages", messages}, {"bos_token", impl_->bos_text}, {"eos_token", impl_->eos_text}};
  if (options.enable_thinking.has_value()) {
    variables["enable_thinking"] = *options.enable_thinking;
  }
  for (const auto& [key, value] : extra.items()) {
    variables[key] = value;
  }
  if (!options.reasoning_effort.empty() && !variables.contains("reasoning_effort")) {
    variables["reasoning_effort"] = options.reasoning_effort;
  }
  if (options.add_generation_prompt) {
    variables["add_generation_prompt"] = true;
  }
  try {
    jinja::context context(impl_->source);
    if (variables.contains("preserve_reasoning") && variables["preserve_reasoning"].is_boolean()) {
      jinja::caps_apply_preserve_reasoning(context, variables["preserve_reasoning"].get<bool>());
    }
    if (variables.contains("reasoning_effort") && variables["reasoning_effort"].is_string() &&
        !variables["reasoning_effort"].get<std::string>().empty()) {
      jinja::caps_apply_reasoning_effort(context, variables["reasoning_effort"].get<std::string>());
    }
    jinja::global_from_json(context, common_json::parse(variables.dump()), jinja::MARK_INPUT);
    // The start and end tokens come from the checkpoint, never from the request.
    context.set_val("bos_token", jinja::mk_val<jinja::value_string>(impl_->bos_text));
    context.set_val("eos_token", jinja::mk_val<jinja::value_string>(impl_->eos_text));
    jinja::runtime runtime(context);
    const jinja::value result = runtime.execute(impl_->program);
    return jinja::runtime::gather_string_parts(result)->as_string().str();
  } catch (const std::exception& e) {
    return rejected("rendering the chat template", e);
  }
}

const std::string& ChatTemplate::source() const {
  return impl_->source;
}

} // namespace cookillm
