#include "core/host_backend.hpp"
#include "kernels/dequant.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

// Packs eight int4 values the way compressed-tensors does: q + 8, element i in bits 4 * i.
std::uint32_t pack(const std::array<int, 8>& q) {
  std::uint32_t word = 0;
  for (int i = 0; i < 8; ++i) {
    word |= static_cast<std::uint32_t>(q[static_cast<std::size_t>(i)] + 8) << (4 * i);
  }
  return word;
}

class DequantInt4Test : public ::testing::Test {
protected:
  TensorView view(void* data, DType dtype, Dims shape, Device device = Device::kHost) {
    return TensorView::contiguous(data, dtype, shape, device).value();
  }

  HostBackend backend_;
};

TEST_F(DequantInt4Test, UnpacksAndScalesEachGroup) {
  // Two rows of 16 columns in groups of 8: scales 1, 2 on row 0 and 0.5, -1 on row 1.
  std::vector<std::uint32_t> packed = {
      pack({-8, -1, 0, 1, 2, 3, 6, 7}), pack({7, 6, 5, 4, 3, 2, 1, 0}),
      pack({1, 1, 1, 1, -2, -2, -2, -2}), pack({-8, 7, -8, 7, 0, 0, 0, 0})};
  std::vector<std::uint16_t> scales = {0x3C00, 0x4000, 0x3800, 0xBC00};
  std::vector<float> out(32, -100.0f);

  ASSERT_TRUE(dequantize_int4(backend_, view(out.data(), DType::kF32, {2, 16}),
                              view(packed.data(), DType::kI32, {2, 2}),
                              view(scales.data(), DType::kF16, {2, 2}), 8)
                  .is_ok());

  // clang-format off
  const std::vector<float> expected = {
      -8, -1, 0, 1, 2, 3, 6, 7,   14, 12, 10, 8, 6, 4, 2, 0,
      0.5f, 0.5f, 0.5f, 0.5f, -1, -1, -1, -1,   8, -7, 8, -7, 0, 0, 0, 0};
  // clang-format on
  EXPECT_EQ(out, expected);
}

TEST_F(DequantInt4Test, GroupsWiderThanOneWordShareAScale) {
  std::vector<std::uint32_t> packed = {pack({1, 2, 3, 4, 5, 6, 7, -8}),
                                       pack({-1, -2, -3, -4, -5, -6, -7, 0})};
  std::vector<std::uint16_t> scales = {0x4000};
  std::vector<float> out(16);
  ASSERT_TRUE(dequantize_int4(backend_, view(out.data(), DType::kF32, {1, 16}),
                              view(packed.data(), DType::kI32, {1, 2}),
                              view(scales.data(), DType::kF16, {1, 1}), 16)
                  .is_ok());
  EXPECT_EQ(out[7], -16.0f);
  EXPECT_EQ(out[8], -2.0f);
  EXPECT_EQ(out[15], 0.0f);
}

TEST_F(DequantInt4Test, RejectsBadArguments) {
  std::vector<std::uint32_t> packed(4);
  std::vector<std::uint16_t> scales(4);
  std::vector<float> out(32);
  const TensorView out_view = view(out.data(), DType::kF32, {2, 16});
  const TensorView packed_view = view(packed.data(), DType::kI32, {2, 2});
  const TensorView scales_view = view(scales.data(), DType::kF16, {2, 2});

  auto message = [&](const TensorView& o, const TensorView& p, const TensorView& s, int group) {
    const Status status = dequantize_int4(backend_, o, p, s, group);
    EXPECT_EQ(status.code(), StatusCode::kInvalidArgument);
    return status.message();
  };

  EXPECT_NE(message(out_view, packed_view, scales_view, 12).find("multiple of 8"),
            std::string::npos);
  EXPECT_NE(message(view(out.data(), DType::kF16, {2, 16}), packed_view, scales_view, 8)
                .find("out is F16, expected F32"),
            std::string::npos);
  EXPECT_NE(message(out_view, view(packed.data(), DType::kI32, {2, 1}), scales_view, 8)
                .find("packed has shape [2,1]"),
            std::string::npos);
  EXPECT_NE(message(out_view, packed_view, view(scales.data(), DType::kF16, {2, 1}), 8)
                .find("scales has shape [2,1]"),
            std::string::npos);
  EXPECT_NE(message(out_view, packed_view, scales_view, 32).find("not a multiple of group_size"),
            std::string::npos);
  EXPECT_NE(
      message(out_view, view(packed.data(), DType::kI32, {2, 2}, Device::kCuda), scales_view, 8)
          .find("packed is on cuda but the backend runs on host"),
      std::string::npos);
  EXPECT_NE(message(out_view.transpose(0, 1).value(), packed_view, scales_view, 8)
                .find("out is not contiguous"),
            std::string::npos);
}

// One Q8_0 row of two blocks, laid out by hand: a binary16 scale, then 32 signed bytes.
TEST(DequantGgml, Q8_0ScalesEachBlock) {
  HostBackend backend;
  std::vector<std::uint8_t> blocks(68);
  const std::uint16_t scales[2] = {0x3800, 0xC000}; // 0.5 and -2
  for (int b = 0; b < 2; ++b) {
    std::memcpy(&blocks[static_cast<std::size_t>(34 * b)], &scales[b], 2);
    for (int j = 0; j < 32; ++j) {
      blocks[static_cast<std::size_t>(34 * b + 2 + j)] = static_cast<std::uint8_t>(j - 16);
    }
  }
  std::vector<float> out(64, -100.0f);
  const Status status = dequantize_ggml(
      backend, TensorView::contiguous(out.data(), DType::kF32, {1, 64}, Device::kHost).value(),
      TensorView::contiguous(blocks.data(), DType::kU8, {1, 68}, Device::kHost).value(),
      GgmlType::kQ8_0);
  ASSERT_TRUE(status.is_ok()) << status.to_string();
  for (int j = 0; j < 32; ++j) {
    EXPECT_EQ(out[static_cast<std::size_t>(j)], 0.5f * static_cast<float>(j - 16));
    EXPECT_EQ(out[static_cast<std::size_t>(32 + j)], -2.0f * static_cast<float>(j - 16));
  }
}

TEST(DequantGgml, RejectsBadArguments) {
  HostBackend backend;
  std::vector<std::uint8_t> blocks(2 * 98);
  std::vector<float> out(2 * 256);
  const TensorView out_view =
      TensorView::contiguous(out.data(), DType::kF32, {2, 256}, Device::kHost).value();
  const TensorView blocks_view =
      TensorView::contiguous(blocks.data(), DType::kU8, {2, 98}, Device::kHost).value();
  auto message = [&](const TensorView& o, const TensorView& b, GgmlType type) {
    const Status status = dequantize_ggml(backend, o, b, type);
    EXPECT_EQ(status.code(), StatusCode::kInvalidArgument);
    return status.message();
  };

  ASSERT_TRUE(dequantize_ggml(backend, out_view, blocks_view, GgmlType::kIQ3_XXS).is_ok());
  EXPECT_NE(message(out_view, blocks_view, GgmlType::kQ4_0).find("Q4_0 is not supported"),
            std::string::npos);
  EXPECT_NE(message(out_view, blocks_view, GgmlType::kIQ3_S).find("blocks has shape [2,98]"),
            std::string::npos);
  EXPECT_NE(
      message(TensorView::contiguous(out.data(), DType::kF32, {4, 128}, Device::kHost).value(),
              blocks_view, GgmlType::kIQ3_XXS)
          .find("not a multiple of the IQ3_XXS block of 256"),
      std::string::npos);
  EXPECT_NE(
      message(out_view,
              TensorView::contiguous(blocks.data(), DType::kI8, {2, 98}, Device::kHost).value(),
              GgmlType::kIQ3_XXS)
          .find("blocks is I8, expected U8"),
      std::string::npos);
}

} // namespace
} // namespace cookillm
