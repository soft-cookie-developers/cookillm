#include "text/text_stream.hpp"

#include <map>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

// Token i is pieces[i].
TextStream::Piece pieces_of(std::vector<std::string> pieces) {
  return [pieces = std::move(pieces)](std::int32_t id) -> Result<std::string> {
    return pieces.at(static_cast<std::size_t>(id));
  };
}

// The whole reasoning and content `ids` give, and the deltas one by one.
struct Streamed {
  TextDelta total;
  std::vector<TextDelta> deltas;
};

Streamed run(TextStream& stream, std::vector<std::int32_t> ids) {
  Streamed out;
  for (const std::int32_t id : ids) {
    const TextDelta delta = stream.push(id).value();
    out.total.reasoning += delta.reasoning;
    out.total.content += delta.content;
    out.deltas.push_back(delta);
  }
  const TextDelta last = stream.finish();
  out.total.reasoning += last.reasoning;
  out.total.content += last.content;
  out.deltas.push_back(last);
  return out;
}

TEST(TextStream, SplitsReasoningFromTheAnswer) {
  TextStreamOptions options;
  options.starts_in_reasoning = true;
  TextStream stream(pieces_of({"Let me ", "think", "</think>", "\n\nThe answer", " is 4."}),
                    options);
  const Streamed out = run(stream, {0, 1, 2, 3, 4});
  EXPECT_EQ(out.total.reasoning, "Let me think");
  EXPECT_EQ(out.total.content, "\n\nThe answer is 4.");
}

TEST(TextStream, FindsTagsSplitAcrossTokensAndOpenedInTheAnswer) {
  TextStreamOptions options;
  TextStream stream(pieces_of({"<th", "ink>hm</", "think>ok"}), options);
  const Streamed out = run(stream, {0, 1, 2});
  EXPECT_EQ(out.total.reasoning, "hm");
  EXPECT_EQ(out.total.content, "ok");
  // Nothing of the half tag went out before it was known.
  EXPECT_TRUE(out.deltas[0].empty());
}

TEST(TextStream, HoldsBackAnUnfinishedCharacter) {
  TextStreamOptions options;
  // U+00E9 is C3 A9, split over two tokens.
  TextStream stream(pieces_of({"caf\xC3", "\xA9!"}), options);
  const Streamed out = run(stream, {0, 1});
  EXPECT_EQ(out.deltas[0].content, "caf");
  EXPECT_EQ(out.deltas[1].content, "\xC3\xA9!");
}

TEST(TextStream, EndsTheAnswerBeforeAStopString) {
  TextStreamOptions options;
  options.stop = {"STOP", ""};
  TextStream stream(pieces_of({"one ST", "OP two", "three"}), options);
  const Streamed out = run(stream, {0, 1, 2});
  EXPECT_EQ(out.total.content, "one ");
  EXPECT_TRUE(stream.stopped());
  EXPECT_TRUE(out.deltas[2].empty());
}

TEST(TextStream, GivesBackAHeldMarkThatNeverCompletes) {
  TextStreamOptions options;
  options.stop = {"STOP"};
  TextStream stream(pieces_of({"a ST"}), options);
  const Streamed out = run(stream, {0});
  EXPECT_EQ(out.deltas[0].content, "a ");
  EXPECT_EQ(out.total.content, "a ST");
}

TEST(TextStream, WithoutTagsEverythingIsTheAnswer) {
  TextStreamOptions options;
  options.think_start.clear();
  options.think_end.clear();
  options.starts_in_reasoning = true;
  TextStream stream(pieces_of({"<think>x</think>"}), options);
  EXPECT_EQ(run(stream, {0}).total.content, "<think>x</think>");
}

TEST(TextStream, TellsWhetherAPromptOpensReasoning) {
  const TextStreamOptions options;
  EXPECT_TRUE(TextStream::opens_reasoning("<|im_start|>assistant\n<think>", options));
  EXPECT_FALSE(TextStream::opens_reasoning("<|im_start|>assistant\n<think></think>", options));
  EXPECT_FALSE(TextStream::opens_reasoning("<|im_start|>assistant\n", options));
}

} // namespace
} // namespace cookillm
