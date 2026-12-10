#include "runtime/sequences.hpp"

#include <array>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

using Ids = std::vector<std::int32_t>;

TEST(SequenceTable, GrowsEachSequenceIntoItsOwnBlocks) {
  // 2 slots, 4 blocks of 2 tokens, at most 2 blocks per sequence.
  SequenceTable table(2, 4, 2, 2);
  const int a = table.add().value();
  const int b = table.add().value();
  EXPECT_EQ(a, 0);
  EXPECT_EQ(b, 1);

  const std::array<int, 2> both = {b, a};
  const StepTensors first = table.step(both).value();
  EXPECT_EQ(first.positions, (Ids{0, 0, 0, 0, 0, 0}));
  EXPECT_EQ(first.cache_slots, (Ids{0, 2}));
  EXPECT_EQ(first.block_tables, (Ids{0, -1, 1, -1}));
  EXPECT_EQ(first.context_lens, (Ids{1, 1}));
  EXPECT_EQ(first.state_slots, (Ids{1, 0}));

  const std::array<int, 1> only_a = {a};
  table.step(only_a).value();
  const StepTensors third = table.step(only_a).value();
  // a's third token opens its second block, the next free one.
  EXPECT_EQ(third.positions, (Ids{2, 2, 2}));
  EXPECT_EQ(third.cache_slots, (Ids{4}));
  EXPECT_EQ(third.block_tables, (Ids{1, 2}));
  EXPECT_EQ(third.context_lens, (Ids{3}));
  EXPECT_EQ(table.length(a).value(), 3);
  EXPECT_EQ(table.length(b).value(), 1);
}

TEST(SequenceTable, RefusesToOverflowAndChangesNothing) {
  SequenceTable table(2, 3, 1, 2);
  const int a = table.add().value();
  const int b = table.add().value();
  EXPECT_EQ(table.add().status().code(), StatusCode::kOutOfMemory);
  const std::array<int, 1> only_a = {a};
  table.step(only_a).value();
  table.step(only_a).value();
  EXPECT_EQ(table.step(only_a).status().code(), StatusCode::kOutOfRange);
  EXPECT_EQ(table.length(a).value(), 2);

  // One block is left, and a step of b plus a full a fails as a whole.
  const std::array<int, 2> both = {b, a};
  EXPECT_EQ(table.step(both).status().code(), StatusCode::kOutOfRange);
  EXPECT_EQ(table.length(b).value(), 0);
  const std::array<int, 1> only_b = {b};
  table.step(only_b).value();
  EXPECT_EQ(table.step(only_b).status().code(), StatusCode::kOutOfMemory);

  const std::array<int, 2> twice = {b, b};
  EXPECT_EQ(table.step(twice).status().message(),
            "sequences: sequence 1 appears twice in one step");
}

TEST(SequenceTable, ReusesTheSlotAndBlocksOfARemovedSequence) {
  SequenceTable table(1, 2, 1, 2);
  const int a = table.add().value();
  const std::array<int, 1> only_a = {a};
  table.step(only_a).value();
  table.step(only_a).value();
  ASSERT_TRUE(table.remove(a).is_ok());
  EXPECT_EQ(table.length(a).status().message(), "sequences: no sequence 0");
  const int again = table.add().value();
  EXPECT_EQ(again, a);
  const std::array<int, 1> only_again = {again};
  const StepTensors step = table.step(only_again).value();
  EXPECT_EQ(step.positions, (Ids{0, 0, 0}));
  EXPECT_EQ(step.block_tables, (Ids{0, -1}));
}

} // namespace
} // namespace cookillm
