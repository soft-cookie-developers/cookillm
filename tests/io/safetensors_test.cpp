#include "io/safetensors.hpp"
#include "safetensors_writer.hpp"
#include "support/temp_dir.hpp"

#include <cstring>
#include <string>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

using testing::safetensors_bytes;
using testing::safetensors_bytes_with_length;
using testing::TempDir;

// Two tensors: "b" (2 x F16 = 4 bytes) then "a" (3 x I8 = 3 bytes), 7 data bytes in all.
const std::string kGoodHeader = R"({"__metadata__":{"format":"pt"},)"
                                R"("b":{"dtype":"F16","shape":[2],"data_offsets":[0,4]},)"
                                R"("a":{"dtype":"I8","shape":[3],"data_offsets":[4,7]}})";
const std::string kGoodData = "\x01\x02\x03\x04\x0a\x0b\x0c";

class SafetensorsTest : public ::testing::Test {
protected:
  Result<SafetensorsFile> open_bytes(const std::string& bytes) {
    dir_.write("t.safetensors", bytes);
    return SafetensorsFile::open(dir_.file("t.safetensors"));
  }

  // Opens a file whose header is `header` and data `data`, expecting a parse error that mentions
  // `fragment`.
  void expect_parse_error(const std::string& header, const std::string& data,
                          const std::string& fragment) {
    const auto file = open_bytes(safetensors_bytes(header, data));
    ASSERT_FALSE(file.is_ok()) << header;
    EXPECT_EQ(file.status().code(), StatusCode::kParseError) << file.status().to_string();
    EXPECT_NE(file.status().message().find(fragment), std::string::npos)
        << file.status().to_string();
  }

  TempDir dir_;
};

TEST_F(SafetensorsTest, ParsesTensorsSortedByName) {
  auto file = open_bytes(safetensors_bytes(kGoodHeader, kGoodData));
  ASSERT_TRUE(file.is_ok()) << file.status().to_string();
  const SafetensorsFile& f = file.value();

  ASSERT_EQ(f.tensors().size(), 2u);
  EXPECT_EQ(f.tensors()[0].name, "a");
  EXPECT_EQ(f.tensors()[1].name, "b");
  EXPECT_EQ(f.header_size(), kGoodHeader.size());
  EXPECT_EQ(f.data_offset(), 8 + kGoodHeader.size());
  EXPECT_EQ(f.file_size(), 8 + kGoodHeader.size() + kGoodData.size());
  EXPECT_EQ(f.metadata().at("format"), "pt");

  const TensorInfo* a = f.find("a");
  ASSERT_NE(a, nullptr);
  EXPECT_EQ(a->dtype, DType::kI8);
  EXPECT_EQ(a->shape, Dims({3}));
  EXPECT_EQ(a->data_begin, 4u);
  EXPECT_EQ(a->nbytes(), 3u);
  EXPECT_EQ(f.find("missing"), nullptr);
}

TEST_F(SafetensorsTest, DataSpansPointIntoTheMapping) {
  auto file = open_bytes(safetensors_bytes(kGoodHeader, kGoodData));
  ASSERT_TRUE(file.is_ok());
  const SafetensorsFile& f = file.value();
  const auto a = f.data(*f.find("a"));
  ASSERT_EQ(a.size(), 3u);
  EXPECT_EQ(std::memcmp(a.data(), "\x0a\x0b\x0c", 3), 0);
  const auto b = f.data(*f.find("b"));
  EXPECT_EQ(std::memcmp(b.data(), "\x01\x02\x03\x04", 4), 0);
  // No copy: the span lies inside the mapped file.
  EXPECT_EQ(a.data(), f.mapping().bytes().data() + f.data_offset() + 4);
}

TEST_F(SafetensorsTest, AcceptsScalarsZeroSizedTensorsAndHeaderPadding) {
  const std::string header = R"({"s":{"dtype":"F32","shape":[],"data_offsets":[0,4]},)"
                             R"("z":{"dtype":"BF16","shape":[0,8],"data_offsets":[4,4]}})"
                             "    "; // trailing spaces pad the header, as writers do for alignment
  auto file = open_bytes(safetensors_bytes(header, std::string(4, '\0')));
  ASSERT_TRUE(file.is_ok()) << file.status().to_string();
  EXPECT_EQ(file.value().find("s")->shape.rank(), 0);
  EXPECT_EQ(file.value().find("z")->nbytes(), 0u);
}

TEST_F(SafetensorsTest, RejectsFilesTooShortForTheLengthPrefix) {
  const auto file = open_bytes("abc");
  EXPECT_EQ(file.status().code(), StatusCode::kParseError);
}

TEST_F(SafetensorsTest, RejectsEmptyFiles) {
  const auto file = open_bytes("");
  EXPECT_EQ(file.status().code(), StatusCode::kIoError);
}

TEST_F(SafetensorsTest, RejectsMissingFiles) {
  const auto file = SafetensorsFile::open(dir_.file("absent.safetensors"));
  EXPECT_EQ(file.status().code(), StatusCode::kIoError);
}

TEST_F(SafetensorsTest, RejectsLengthPastEndOfFile) {
  const auto file = open_bytes(safetensors_bytes_with_length(1000, kGoodHeader, kGoodData));
  EXPECT_EQ(file.status().code(), StatusCode::kParseError);
  EXPECT_NE(file.status().message().find("past the end"), std::string::npos);
}

TEST_F(SafetensorsTest, RejectsLengthOverTheFormatLimit) {
  const auto file = open_bytes(safetensors_bytes_with_length(200'000'000, kGoodHeader, kGoodData));
  EXPECT_EQ(file.status().code(), StatusCode::kParseError);
  EXPECT_NE(file.status().message().find("100 MB"), std::string::npos);
}

TEST_F(SafetensorsTest, RejectsMalformedHeaders) {
  expect_parse_error("{not json", "", "not valid JSON");
  expect_parse_error("[1,2,3]", "", "not a JSON object");
  expect_parse_error(R"({"__metadata__":[1]})", "", "__metadata__");
  expect_parse_error(R"({"__metadata__":{"k":1}})", "", "not a string");
  expect_parse_error(R"({"t":5})", "", "not a JSON object");
  expect_parse_error(R"({"t":{"dtype":"F16","shape":[2]}})", "", "data_offsets");
}

TEST_F(SafetensorsTest, RejectsBadEntries) {
  expect_parse_error(R"({"t":{"dtype":"F4","shape":[2],"data_offsets":[0,1]}})", "x",
                     "unsupported dtype F4");
  expect_parse_error(R"({"t":{"dtype":"F16","shape":[-2],"data_offsets":[0,4]}})", "abcd",
                     "non-negative");
  expect_parse_error(R"({"t":{"dtype":"F16","shape":[2.5],"data_offsets":[0,4]}})", "abcd",
                     "non-negative");
  expect_parse_error(R"({"t":{"dtype":"F16","shape":[1,1,1,1,1,1,1],"data_offsets":[0,2]}})", "ab",
                     "rank 7");
  expect_parse_error(R"({"t":{"dtype":"F16","shape":[2],"data_offsets":[0]}})", "abcd",
                     "two integers");
  expect_parse_error(R"({"t":{"dtype":"F16","shape":[2],"data_offsets":[4,0]}})", "abcd",
                     "end before they begin");
  expect_parse_error(R"({"t":{"dtype":"F16","shape":[3],"data_offsets":[0,4]}})", "abcd",
                     "needs 6 bytes");
  expect_parse_error(
      R"({"t":{"dtype":"F64","shape":[4294967296,4294967296],"data_offsets":[0,8]}})", "abcdefgh",
      "overflows");
}

TEST_F(SafetensorsTest, RejectsRangesThatDoNotTileTheData) {
  // Past the end of the data section.
  expect_parse_error(R"({"t":{"dtype":"I8","shape":[8],"data_offsets":[0,8]}})", "abcd",
                     "past the data section");
  // Overlap.
  expect_parse_error(R"({"x":{"dtype":"I8","shape":[3],"data_offsets":[0,3]},)"
                     R"("y":{"dtype":"I8","shape":[2],"data_offsets":[2,4]}})",
                     "abcd", "overlaps");
  // A gap between tensors.
  expect_parse_error(R"({"x":{"dtype":"I8","shape":[1],"data_offsets":[0,1]},)"
                     R"("y":{"dtype":"I8","shape":[2],"data_offsets":[2,4]}})",
                     "abcd", "unused bytes 1 to 2");
  // Trailing bytes nothing claims.
  expect_parse_error(R"({"x":{"dtype":"I8","shape":[2],"data_offsets":[0,2]}})", "abcd",
                     "tensors cover 2");
}

} // namespace
} // namespace cookillm
