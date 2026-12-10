// The checkpoint's tokenizer on a few known ids, recorded from llama-server's /tokenize for the
// Qwen4 checkpoint. Every golden prompt is compared by tools/golden/check_text.py. Skips without
// COOKILLM_GGUF_PATH in host.env.

#include "support/host_env.hpp"
#include "text/chat_template.hpp"
#include "text/tokenizer.hpp"

#include <cstdint>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

struct Loaded {
  GgufFile file;
  Tokenizer tokenizer;
};

std::optional<Loaded> load_checkpoint() {
  const std::string path = testing::host_env("COOKILLM_GGUF_PATH");
  if (path.empty()) {
    return std::nullopt;
  }
  Result<GgufFile> file = GgufFile::open(path);
  EXPECT_TRUE(file.is_ok()) << file.status().to_string();
  Result<Tokenizer> tokenizer = Tokenizer::load(file.value());
  EXPECT_TRUE(tokenizer.is_ok()) << tokenizer.status().to_string();
  return Loaded{std::move(file).value(), std::move(tokenizer).value()};
}

TEST(TokenizerReference, EncodesAndDecodesAsLlamaCpp) {
  std::optional<Loaded> loaded = load_checkpoint();
  if (!loaded) {
    GTEST_SKIP() << "COOKILLM_GGUF_PATH not set in host.env";
  }
  const Tokenizer& tokenizer = loaded->tokenizer;
  EXPECT_EQ(tokenizer.encode("Hello world <|im_start|>", false, true).value(),
            (std::vector<std::int32_t>{9419, 1814, 220, 248045}));
  // Without parse_special the control token's text is plain characters.
  EXPECT_NE(tokenizer.encode("<|im_start|>", false, false).value(),
            (std::vector<std::int32_t>{248045}));
  const std::vector<std::int32_t> ids{9419, 1814, 220, 248045};
  EXPECT_EQ(tokenizer.decode(ids, true).value(), "Hello world <|im_start|>");
  EXPECT_EQ(tokenizer.decode(ids, false).value(), "Hello world ");
  EXPECT_EQ(tokenizer.piece(248045, true).value(), "<|im_start|>");
  EXPECT_EQ(tokenizer.piece(tokenizer.vocab_size(), true).status().code(),
            StatusCode::kInvalidArgument);
  EXPECT_TRUE(tokenizer.ends_generation(248046)); // <|im_end|>
  EXPECT_FALSE(tokenizer.ends_generation(9419));
}

TEST(TokenizerReference, RendersTheCheckpointsChatTemplate) {
  std::optional<Loaded> loaded = load_checkpoint();
  if (!loaded) {
    GTEST_SKIP() << "COOKILLM_GGUF_PATH not set in host.env";
  }
  const Result<ChatTemplate> chat = ChatTemplate::from_checkpoint(loaded->file, loaded->tokenizer);
  ASSERT_TRUE(chat.is_ok()) << chat.status().to_string();
  ChatRenderOptions options;
  options.enable_thinking = false;
  options.extra_variables_json = R"({"reasoning_effort": "off"})";
  EXPECT_EQ(chat.value().render(R"([{"role": "user", "content": "Hi"}])", options).value(),
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>");
}

} // namespace
} // namespace cookillm
