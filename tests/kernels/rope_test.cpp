#include "core/half.hpp"
#include "core/host_backend.hpp"
#include "kernels/rope.hpp"

#include <cmath>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

TEST(RopeTable, InterleavesTheMropeSections) {
  RopeParams params;
  params.rotary_dim = 64;
  params.theta = 1e7;
  params.mrope_section = {11, 11, 10};
  const RopeTable table = make_rope_table(params).value();
  ASSERT_EQ(table.pairs, 32);
  // Height takes 1, 4, ..., 31 (11 frequencies), width 2, 5, ..., 29 (10), temporal the rest (11).
  int counts[3] = {0, 0, 0};
  for (int j = 0; j < 32; ++j) {
    const int axis = table.axis[static_cast<std::size_t>(j)];
    ++counts[axis];
    EXPECT_EQ(axis, j % 3 == 0 ? 0 : j % 3) << j;
  }
  EXPECT_EQ(counts[0], 11);
  EXPECT_EQ(counts[1], 11);
  EXPECT_EQ(counts[2], 10);
  EXPECT_EQ(table.inv_freq[0], 1.0f);
  EXPECT_NEAR(table.inv_freq[16], 1.0 / std::sqrt(1e7), 1e-10);
}

TEST(RopeTable, UsesTheTemporalAxisWithoutSections) {
  RopeParams params;
  params.rotary_dim = 8;
  params.theta = 10000;
  const RopeTable table = make_rope_table(params).value();
  for (int j = 0; j < 4; ++j) {
    EXPECT_EQ(table.axis[static_cast<std::size_t>(j)], 0);
  }
}

TEST(RopeTable, RejectsBadParams) {
  RopeParams params;
  params.rotary_dim = 63;
  params.theta = 1e7;
  EXPECT_EQ(make_rope_table(params).status().code(), StatusCode::kInvalidArgument);
  params.rotary_dim = 64;
  params.mrope_section = {11, 11, 11};
  EXPECT_EQ(make_rope_table(params).status().message(),
            "make_rope_table: mrope sections 11,11,11 do not add up to 32 frequencies");
  params.mrope_section = {};
  params.theta = 0.0;
  EXPECT_EQ(make_rope_table(params).status().message(), "make_rope_table: theta must be positive");
}

TEST(ApplyRope, RotatesPairsAndLeavesTheRestOfTheHead) {
  HostBackend backend;
  RopeParams params;
  params.rotary_dim = 4;
  params.theta = 10000;
  const RopeTable table = make_rope_table(params).value();
  // One token, one head of 6: pairs (0, 2) and (1, 3) rotate, 4 and 5 pass through.
  std::vector<std::uint16_t> x;
  for (const float v : {1.0f, 1.0f, 0.0f, 0.0f, 5.0f, -5.0f}) {
    x.push_back(float_to_bf16_bits(v));
  }
  std::vector<std::int32_t> positions = {2, 0, 0};
  ASSERT_TRUE(
      apply_rope(
          backend, TensorView::contiguous(x.data(), DType::kBF16, {1, 1, 6}, Device::kHost).value(),
          TensorView::contiguous(positions.data(), DType::kI32, {1, 3}, Device::kHost).value(),
          table)
          .is_ok());
  // Pair 0 turns by 2 radians, pair 1 by 2 / 100.
  EXPECT_EQ(x[0], float_to_bf16_bits(std::cos(2.0f)));
  EXPECT_EQ(x[2], float_to_bf16_bits(std::sin(2.0f)));
  EXPECT_EQ(x[1], float_to_bf16_bits(std::cos(0.02f)));
  EXPECT_EQ(x[3], float_to_bf16_bits(std::sin(0.02f)));
  EXPECT_EQ(bf16_bits_to_float(x[4]), 5.0f);
  EXPECT_EQ(bf16_bits_to_float(x[5]), -5.0f);
}

TEST(ApplyRope, RejectsATableWiderThanTheHead) {
  HostBackend backend;
  RopeParams params;
  params.rotary_dim = 8;
  params.theta = 10000;
  const RopeTable table = make_rope_table(params).value();
  std::vector<std::uint16_t> x(6);
  std::vector<std::int32_t> positions(3);
  EXPECT_EQ(
      apply_rope(
          backend, TensorView::contiguous(x.data(), DType::kBF16, {1, 1, 6}, Device::kHost).value(),
          TensorView::contiguous(positions.data(), DType::kI32, {1, 3}, Device::kHost).value(),
          table)
          .message(),
      "apply_rope: the table rotates 8 values but heads have 6");
}

} // namespace
} // namespace cookillm
