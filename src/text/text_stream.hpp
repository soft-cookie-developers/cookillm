#pragma once

// Generated tokens turned into text as they come, split into reasoning and the answer: what the
// model writes between its thinking tags is reasoning, the rest is the answer. Text is held back
// while it may still turn out to be part of a tag, of a stop string or of a UTF-8 character, so
// each piece handed out is final.

#include "core/status.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace cookillm {

struct TextDelta {
  std::string reasoning;
  std::string content;

  bool empty() const { return reasoning.empty() && content.empty(); }
};

struct TextStreamOptions {
  // The tags around reasoning; empty when the model has none.
  std::string think_start = "<think>";
  std::string think_end = "</think>";
  // Whether the prompt left the model inside its reasoning (it ends with an open think_start).
  bool starts_in_reasoning = false;
  // The answer ends before the first of these; neither it nor what follows is handed out.
  std::vector<std::string> stop;
};

class TextStream {
public:
  // A token's bytes, as Tokenizer::piece gives them with special tokens rendered.
  using Piece = std::function<Result<std::string>(std::int32_t)>;

  TextStream(Piece piece, TextStreamOptions options);

  // The text `id` completes. Once a stop string has appeared, nothing more.
  Result<TextDelta> push(std::int32_t id);

  // Everything held back, at the end of the generation.
  TextDelta finish();

  // Whether a stop string has appeared.
  bool stopped() const { return stopped_; }

  // Whether `prompt` leaves the model inside its reasoning: its last think_start comes after its
  // last think_end.
  static bool opens_reasoning(std::string_view prompt, const TextStreamOptions& options);

private:
  // Moves what `pending_` can give out into `out`.
  void drain(TextDelta& out);

  Piece piece_;
  TextStreamOptions options_;
  bool reasoning_ = false;
  bool stopped_ = false;
  std::string bytes_;   // the tail of a UTF-8 character still to come
  std::string pending_; // whole characters not yet handed out
};

} // namespace cookillm
