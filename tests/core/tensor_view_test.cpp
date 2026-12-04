#include "core/tensor_view.hpp"

#include <array>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

TEST(Dims, ProductAndPrinting) {
  EXPECT_EQ(Dims({2, 3, 4}).product(), 24);
  EXPECT_EQ(Dims().product(), 1);
  EXPECT_EQ(Dims({5, 0}).product(), 0);
  EXPECT_EQ(Dims({10240, 640}).to_string(), "[10240,640]");
  EXPECT_EQ(Dims().to_string(), "[]");
}

TEST(Dims, FromRejectsTooManyExtents) {
  const std::vector<std::int64_t> seven(7, 1);
  EXPECT_EQ(Dims::from(seven).status().code(), StatusCode::kInvalidArgument);
  const std::vector<std::int64_t> six(6, 2);
  ASSERT_TRUE(Dims::from(six).is_ok());
  EXPECT_EQ(Dims::from(six).value().rank(), 6);
}

TEST(Dims, ContiguousStridesAreRowMajor) {
  EXPECT_EQ(contiguous_strides(Dims({2, 3, 4})), Dims({12, 4, 1}));
  EXPECT_EQ(contiguous_strides(Dims({7})), Dims({1}));
  EXPECT_EQ(contiguous_strides(Dims()), Dims());
}

class TensorViewTest : public ::testing::Test {
protected:
  std::array<float, 24> storage{};
};

TEST_F(TensorViewTest, ContiguousViewBasics) {
  auto view = TensorView::contiguous(storage.data(), DType::kF32, Dims({2, 3, 4}), Device::kHost);
  ASSERT_TRUE(view.is_ok());
  const TensorView& v = view.value();
  EXPECT_EQ(v.rank(), 3);
  EXPECT_EQ(v.numel(), 24);
  EXPECT_EQ(v.nbytes(), 96);
  EXPECT_EQ(v.strides(), Dims({12, 4, 1}));
  EXPECT_TRUE(v.is_contiguous());
}

TEST_F(TensorViewTest, RejectsNegativeExtentsAndRankMismatch) {
  EXPECT_FALSE(
      TensorView::contiguous(storage.data(), DType::kF32, Dims({2, -1}), Device::kHost).is_ok());
  EXPECT_FALSE(
      TensorView::strided(storage.data(), DType::kF32, Dims({2, 3}), Dims({3}), Device::kHost)
          .is_ok());
  EXPECT_FALSE(
      TensorView::strided(storage.data(), DType::kF32, Dims({2, 3}), Dims({3, -1}), Device::kHost)
          .is_ok());
}

TEST_F(TensorViewTest, ElementOffsetFollowsStrides) {
  auto v =
      TensorView::contiguous(storage.data(), DType::kF32, Dims({2, 3, 4}), Device::kHost).value();
  const std::array<std::int64_t, 3> index{1, 2, 3};
  ASSERT_TRUE(v.element_offset(index).is_ok());
  EXPECT_EQ(v.element_offset(index).value(), 1 * 12 + 2 * 4 + 3);

  const std::array<std::int64_t, 3> outside{2, 0, 0};
  EXPECT_EQ(v.element_offset(outside).status().code(), StatusCode::kOutOfRange);
  const std::array<std::int64_t, 2> short_index{0, 0};
  EXPECT_EQ(v.element_offset(short_index).status().code(), StatusCode::kInvalidArgument);
}

TEST_F(TensorViewTest, NarrowShiftsPointerAndKeepsStrides) {
  auto v =
      TensorView::contiguous(storage.data(), DType::kF32, Dims({2, 3, 4}), Device::kHost).value();
  auto rows = v.narrow(1, 1, 2);
  ASSERT_TRUE(rows.is_ok());
  EXPECT_EQ(rows.value().shape(), Dims({2, 2, 4}));
  EXPECT_EQ(rows.value().strides(), v.strides());
  EXPECT_EQ(rows.value().data(), static_cast<void*>(storage.data() + 4));
  // A middle-dimension slice of a multi-row tensor is no longer contiguous.
  EXPECT_FALSE(rows.value().is_contiguous());

  auto first = v.narrow(0, 0, 1);
  ASSERT_TRUE(first.is_ok());
  EXPECT_TRUE(first.value().is_contiguous());

  EXPECT_EQ(v.narrow(1, 2, 2).status().code(), StatusCode::kOutOfRange);
  EXPECT_EQ(v.narrow(3, 0, 1).status().code(), StatusCode::kOutOfRange);
  EXPECT_EQ(v.narrow(0, -1, 1).status().code(), StatusCode::kOutOfRange);
}

TEST_F(TensorViewTest, TransposeSwapsShapeAndStrides) {
  auto v = TensorView::contiguous(storage.data(), DType::kF32, Dims({4, 6}), Device::kHost).value();
  auto t = v.transpose(0, 1);
  ASSERT_TRUE(t.is_ok());
  EXPECT_EQ(t.value().shape(), Dims({6, 4}));
  EXPECT_EQ(t.value().strides(), Dims({1, 6}));
  EXPECT_FALSE(t.value().is_contiguous());

  const std::array<std::int64_t, 2> index{5, 3};
  EXPECT_EQ(t.value().element_offset(index).value(), 3 * 6 + 5);
  EXPECT_EQ(v.transpose(0, 2).status().code(), StatusCode::kOutOfRange);
}

TEST_F(TensorViewTest, UnitDimensionsIgnoreTheirStride) {
  auto v =
      TensorView::strided(storage.data(), DType::kF32, Dims({1, 4}), Dims({99, 1}), Device::kHost);
  ASSERT_TRUE(v.is_ok());
  EXPECT_TRUE(v.value().is_contiguous());
}

} // namespace
} // namespace cookillm
