// The chat template through llama.cpp's Jinja engine, on small templates. The checkpoint's own
// template and tokenizer are checked against llama-server's recorded prompts by
// tools/golden/check_text.py.

#include "text/chat_template.hpp"

#include <string>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

constexpr const char* kChatml =
    "{%- for message in messages -%}"
    "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' -}}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}"
    "{%- if not enable_thinking -%}{{- '<think></think>' -}}{%- endif -%}{%- endif -%}";

TEST(ChatTemplate, RendersMessagesAndTheGenerationPrompt) {
  const ChatTemplate chat = ChatTemplate::parse(kChatml, "", "<|im_end|>").value();
  ChatRenderOptions options;
  options.enable_thinking = false;
  const Result<std::string> prompt = chat.render(R"([{"role": "user", "content": "Hi"}])", options);
  ASSERT_TRUE(prompt.is_ok()) << prompt.status().to_string();
  EXPECT_EQ(prompt.value(),
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>");

  options.add_generation_prompt = false;
  EXPECT_EQ(chat.render(R"([{"role": "user", "content": "Hi"}])", options).value(),
            "<|im_start|>user\nHi<|im_end|>\n");
}

TEST(ChatTemplate, JoinsTextPartsForATemplateThatReadsStrings) {
  const ChatTemplate chat = ChatTemplate::parse(kChatml, "", "").value();
  ChatRenderOptions options;
  options.add_generation_prompt = false;
  const Result<std::string> prompt = chat.render(
      R"([{"role": "user", "content": [{"type": "text", "text": "a"},
                                       {"type": "image_url", "image_url": "x"},
                                       {"type": "text", "text": "b"}]}])",
      options);
  ASSERT_TRUE(prompt.is_ok()) << prompt.status().to_string();
  EXPECT_EQ(prompt.value(), "<|im_start|>user\na\nb<|im_end|>\n");
}

TEST(ChatTemplate, TakesExtraVariablesAndKeepsTheCheckpointsTokens) {
  const ChatTemplate chat =
      ChatTemplate::parse("{{ bos_token }}{{ greeting }}{{ messages | length }}", "<s>", "</s>")
          .value();
  ChatRenderOptions options;
  options.extra_variables_json = R"({"greeting": "hello ", "bos_token": "injected"})";
  EXPECT_EQ(chat.render("[]", options).value(), "<s>hello 0");
}

TEST(ChatTemplate, ReportsBadInput) {
  EXPECT_EQ(ChatTemplate::parse("{% for %}", "", "").status().code(), StatusCode::kInvalidArgument);
  const ChatTemplate chat = ChatTemplate::parse(kChatml, "", "").value();
  EXPECT_EQ(chat.render("not json", {}).status().code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(chat.render(R"({"role": "user"})", {}).status().code(), StatusCode::kInvalidArgument);
  ChatRenderOptions not_an_object;
  not_an_object.extra_variables_json = "[1]";
  EXPECT_EQ(chat.render("[]", not_an_object).status().code(), StatusCode::kInvalidArgument);
}

} // namespace
} // namespace cookillm
