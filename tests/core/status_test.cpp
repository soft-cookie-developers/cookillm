#include "core/status.hpp"

#include <memory>
#include <string>
#include <utility>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

Result<int> half(int value) {
  if (value % 2 != 0) {
    return Status(StatusCode::kInvalidArgument, "odd");
  }
  return value / 2;
}

Result<int> quarter(int value) {
  int h = 0;
  COOKILLM_ASSIGN_OR_RETURN(h, half(value));
  return half(h);
}

Status check_positive(int value) {
  if (value <= 0) {
    return Status(StatusCode::kOutOfRange, "not positive");
  }
  return Status::ok();
}

Status check_both(int a, int b) {
  COOKILLM_RETURN_IF_ERROR(check_positive(a));
  COOKILLM_RETURN_IF_ERROR(check_positive(b));
  return Status::ok();
}

TEST(Status, OkByDefault) {
  const Status status;
  EXPECT_TRUE(status.is_ok());
  EXPECT_EQ(status.to_string(), "ok");
}

TEST(Status, CarriesCodeAndMessage) {
  const Status status(StatusCode::kNotFound, "no such tensor");
  EXPECT_FALSE(status.is_ok());
  EXPECT_EQ(status.code(), StatusCode::kNotFound);
  EXPECT_EQ(status.to_string(), "not found: no such tensor");
}

TEST(Status, WithContextPrependsAndKeepsCode) {
  const Status status =
      Status(StatusCode::kParseError, "bad dtype").with_context("shard.safetensors");
  EXPECT_EQ(status.code(), StatusCode::kParseError);
  EXPECT_EQ(status.message(), "shard.safetensors: bad dtype");
  EXPECT_TRUE(Status::ok().with_context("anything").is_ok());
}

TEST(Result, ValueAndErrorPaths) {
  const Result<int> good = quarter(8);
  ASSERT_TRUE(good.is_ok());
  EXPECT_EQ(good.value(), 2);
  EXPECT_TRUE(good.status().is_ok());

  const Result<int> bad = quarter(6); // 6 / 2 = 3 is odd
  ASSERT_FALSE(bad.is_ok());
  EXPECT_EQ(bad.status().code(), StatusCode::kInvalidArgument);
}

TEST(Result, ReturnIfErrorStopsAtFirstFailure) {
  EXPECT_TRUE(check_both(1, 2).is_ok());
  EXPECT_EQ(check_both(0, 2).code(), StatusCode::kOutOfRange);
  EXPECT_EQ(check_both(1, -1).code(), StatusCode::kOutOfRange);
}

TEST(Result, MovesOutMoveOnlyValues) {
  Result<std::unique_ptr<int>> result(std::make_unique<int>(7));
  ASSERT_TRUE(result.is_ok());
  std::unique_ptr<int> owned = std::move(result).value();
  EXPECT_EQ(*owned, 7);
}

} // namespace
} // namespace cookillm
