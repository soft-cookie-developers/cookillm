#include "core/half.hpp"
#include "core/host_backend.hpp"
#include "kernels/embedding.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

std::uint32_t pack(const std::array<int, 4>& q) {
  std::uint32_t word = 0;
  for (int i = 0; i < 4; ++i) {
    word |= static_cast<std::uint32_t>(q[static_cast<std::size_t>(i)] + 128) << (8 * i);
  }
  return word;
}

TensorView view(void* data, DType dtype, Dims shape) {
  return TensorView::contiguous(data, dtype, shape, Device::kHost).value();
}

class EmbedInt8Test : public ::testing::Test {
protected:
  // Three rows of eight values in groups of four.
  std::vector<std::uint32_t> table_ = {
      pack({1, -1, 127, -128}), pack({0, 2, 3, 4}),     // row 0, scales 1 and 0.5
      pack({5, 6, 7, 8}),       pack({-5, -6, -7, -8}), // row 1, scales 2 and -1
      pack({0, 0, 0, 0}),       pack({100, 0, 0, 0}),   // row 2, scales 1 and 1/3 in bf16
  };
  std::vector<std::uint16_t> scales_ = {float_to_bf16_bits(1.0f), float_to_bf16_bits(0.5f),
                                        float_to_bf16_bits(2.0f), float_to_bf16_bits(-1.0f),
                                        float_to_bf16_bits(1.0f), float_to_bf16_bits(1.0f / 3.0f)};
  HostBackend backend_;
};

TEST_F(EmbedInt8Test, LooksUpAndDequantizesRows) {
  std::vector<std::int32_t> ids = {2, 0, 1, 0};
  std::vector<std::uint16_t> out(4 * 8);
  ASSERT_TRUE(embed_int8(backend_, view(out.data(), DType::kBF16, {4, 8}),
                         view(ids.data(), DType::kI32, {4}),
                         view(table_.data(), DType::kI32, {3, 2}),
                         view(scales_.data(), DType::kBF16, {3, 2}), 4)
                  .is_ok());
  const std::vector<float> row0 = {1, -1, 127, -128, 0, 1, 1.5f, 2};
  const std::vector<float> row1 = {10, 12, 14, 16, 5, 6, 7, 8};
  for (int i = 0; i < 8; ++i) {
    EXPECT_EQ(bf16_bits_to_float(out[static_cast<std::size_t>(8 + i)]), row0[i]) << i;
    EXPECT_EQ(bf16_bits_to_float(out[static_cast<std::size_t>(24 + i)]), row0[i]) << i;
    EXPECT_EQ(bf16_bits_to_float(out[static_cast<std::size_t>(16 + i)]), row1[i]) << i;
  }
  // 100 times the bf16 value of 1/3, rounded to bf16 once.
  const float third = bf16_bits_to_float(float_to_bf16_bits(1.0f / 3.0f));
  EXPECT_EQ(out[4], float_to_bf16_bits(100.0f * third));
}

TEST_F(EmbedInt8Test, GivesNanRowsForIdsOutsideTheTable) {
  std::vector<std::int32_t> ids = {3, -1};
  std::vector<std::uint16_t> out(2 * 8);
  ASSERT_TRUE(embed_int8(backend_, view(out.data(), DType::kBF16, {2, 8}),
                         view(ids.data(), DType::kI32, {2}),
                         view(table_.data(), DType::kI32, {3, 2}),
                         view(scales_.data(), DType::kBF16, {3, 2}), 4)
                  .is_ok());
  for (const std::uint16_t bits : out) {
    EXPECT_TRUE(std::isnan(bf16_bits_to_float(bits)));
  }
}

TEST_F(EmbedInt8Test, RejectsBadArguments) {
  std::vector<std::int32_t> ids = {0};
  std::vector<std::uint16_t> out(8);
  auto message = [&](const TensorView& o, const TensorView& s, int group) {
    const Status status = embed_int8(backend_, o, view(ids.data(), DType::kI32, {1}),
                                     view(table_.data(), DType::kI32, {3, 2}), s, group);
    EXPECT_EQ(status.code(), StatusCode::kInvalidArgument);
    return status.message();
  };
  const TensorView scales = view(scales_.data(), DType::kBF16, {3, 2});
  EXPECT_EQ(message(view(out.data(), DType::kBF16, {1, 8}), scales, 6),
            "embed_int8: group_size 6 is not a positive multiple of 4");
  EXPECT_EQ(message(view(out.data(), DType::kBF16, {1, 4}), scales, 4),
            "embed_int8: out has shape [1,4], expected [1,8]");
  EXPECT_EQ(
      message(view(out.data(), DType::kBF16, {1, 8}), view(scales_.data(), DType::kF16, {3, 2}), 4),
      "embed_int8: scales is F16, expected BF16");
}

} // namespace
} // namespace cookillm
