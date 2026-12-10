#include "gguf_writer.hpp"
#include "io/gguf.hpp"
#include "support/temp_dir.hpp"

#include <cstring>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

using testing::GgufWriter;
using testing::le_bytes;
using testing::TempDir;
namespace type = testing::gguf_type;

constexpr std::uint32_t kF32 = 0;
constexpr std::uint32_t kQ8_0 = 8;
constexpr std::uint32_t kIQ3_XXS = 18;

std::string filled(std::size_t n, char c) {
  return std::string(n, c);
}

// Two tensors with different block sizes, a little of every kind of metadata.
GgufWriter good_writer() {
  GgufWriter w;
  w.add_string("general.architecture", "qwen4");
  w.add<std::uint32_t>("qwen4.block_count", type::kU32, 41);
  w.add<std::int32_t>("split.tensors.count", type::kI32, 2);
  w.add<float>("qwen4.rope.freq_base", type::kF32, 1.0e7f);
  w.add<std::uint8_t>("tokenizer.ggml.add_bos_token", type::kBool, 1);
  w.add_array<std::int32_t>("tokenizer.ggml.token_type", type::kI32, {1, 3, 1});
  w.add_string_array("tokenizer.ggml.tokens", {"a", "", "bcd"});
  // "w" is Q8_0 [64, 2]: 2 rows of 2 blocks of 34 bytes. "b" is F32 [3].
  w.add_tensor("w", kQ8_0, {64, 2}, filled(136, 'w'));
  w.add_tensor("b", kF32, {3}, filled(12, 'b'));
  return w;
}

class GgufTest : public ::testing::Test {
protected:
  Result<GgufFile> open_bytes(const std::string& bytes) {
    dir_.write("t.gguf", bytes);
    return GgufFile::open(dir_.file("t.gguf"));
  }

  void expect_parse_error(const std::string& bytes, const std::string& fragment) {
    const auto file = open_bytes(bytes);
    ASSERT_FALSE(file.is_ok()) << "expected an error mentioning: " << fragment;
    EXPECT_EQ(file.status().code(), StatusCode::kParseError) << file.status().to_string();
    EXPECT_NE(file.status().message().find(fragment), std::string::npos)
        << file.status().to_string();
  }

  TempDir dir_;
};

TEST_F(GgufTest, ParsesMetadataAndTensors) {
  auto opened = open_bytes(good_writer().bytes());
  ASSERT_TRUE(opened.is_ok()) << opened.status().to_string();
  const GgufFile& f = opened.value();

  EXPECT_EQ(f.version(), 3u);
  EXPECT_EQ(f.alignment(), 32u);
  EXPECT_EQ(f.data_offset() % 32, 0u);
  ASSERT_EQ(f.metadata().size(), 7u);
  EXPECT_EQ(f.metadata()[0].key, "general.architecture");

  EXPECT_EQ(std::get<std::string_view>(f.find_metadata("general.architecture")->value), "qwen4");
  EXPECT_EQ(f.metadata_uint("qwen4.block_count").value(), 41u);
  EXPECT_EQ(f.metadata_uint("split.tensors.count").value(), 2u);
  EXPECT_EQ(std::get<float>(f.find_metadata("qwen4.rope.freq_base")->value), 1.0e7f);
  EXPECT_TRUE(std::get<bool>(f.find_metadata("tokenizer.ggml.add_bos_token")->value));
  EXPECT_EQ(f.metadata_uint("missing").status().code(), StatusCode::kNotFound);
  EXPECT_EQ(f.metadata_uint("general.architecture").status().code(), StatusCode::kParseError);

  const auto& types = std::get<GgufArray>(f.find_metadata("tokenizer.ggml.token_type")->value);
  EXPECT_EQ(types.element_type, GgufValueType::kI32);
  EXPECT_EQ(types.count, 3u);
  EXPECT_EQ(types.elements.size(), 12u);
  std::int32_t third = 0;
  std::memcpy(&third, types.elements.data() + 8, 4);
  EXPECT_EQ(third, 1);

  const GgufKeyValue* tokens = f.find_metadata("tokenizer.ggml.tokens");
  const auto& strings = std::get<GgufArray>(tokens->value);
  EXPECT_EQ(strings.element_type, GgufValueType::kString);
  EXPECT_EQ(strings.count, 3u);
  EXPECT_EQ(strings.elements.size(), 3 * 8 + 4u);
  // The encoding covers element type, count and elements.
  EXPECT_EQ(tokens->encoding.size(), 4 + 8 + strings.elements.size());

  ASSERT_EQ(f.tensors().size(), 2u);
  EXPECT_EQ(f.tensors()[0].name, "b");
  EXPECT_EQ(f.tensors()[1].name, "w");

  const GgufTensorInfo* w = f.find("w");
  ASSERT_NE(w, nullptr);
  EXPECT_EQ(w->type, GgmlType::kQ8_0);
  EXPECT_EQ(w->dims, (std::vector<std::uint64_t>{64, 2}));
  EXPECT_EQ(w->elements(), 128u);
  EXPECT_EQ(w->offset, 0u);
  EXPECT_EQ(w->nbytes, 136u);
  EXPECT_EQ(std::string(reinterpret_cast<const char*>(f.data(*w).data()), 136), filled(136, 'w'));

  const GgufTensorInfo* b = f.find("b");
  ASSERT_NE(b, nullptr);
  EXPECT_EQ(b->offset, 160u); // 136 padded to 32
  EXPECT_EQ(b->nbytes, 12u);
  EXPECT_EQ(std::string(reinterpret_cast<const char*>(f.data(*b).data()), 12), filled(12, 'b'));
  EXPECT_EQ(f.find("missing"), nullptr);
}

TEST_F(GgufTest, HonoursDeclaredAlignment) {
  GgufWriter w;
  w.alignment = 64;
  w.add<std::uint32_t>("general.alignment", type::kU32, 64);
  w.add_tensor("x", kF32, {5}, filled(20, 'x'));
  w.add_tensor("y", kF32, {1}, filled(4, 'y'));
  auto f = open_bytes(w.bytes());
  ASSERT_TRUE(f.is_ok()) << f.status().to_string();
  EXPECT_EQ(f.value().alignment(), 64u);
  EXPECT_EQ(f.value().data_offset() % 64, 0u);
  EXPECT_EQ(f.value().find("y")->offset, 64u);
}

TEST_F(GgufTest, AcceptsVersionTwoAndScalarTensors) {
  GgufWriter w;
  w.version = 2;
  w.add_tensor("s", kF32, {}, filled(4, 's'));
  auto f = open_bytes(w.bytes());
  ASSERT_TRUE(f.is_ok()) << f.status().to_string();
  EXPECT_TRUE(f.value().find("s")->dims.empty());
  EXPECT_EQ(f.value().find("s")->nbytes, 4u);
}

TEST_F(GgufTest, AcceptsMetadataOnlyFile) {
  GgufWriter w;
  w.add_string("general.name", "x");
  auto f = open_bytes(w.bytes());
  ASSERT_TRUE(f.is_ok()) << f.status().to_string();
  EXPECT_TRUE(f.value().tensors().empty());
}

// Every truncation of a valid file must fail cleanly, wherever the cut lands.
TEST_F(GgufTest, RejectsEveryTruncation) {
  const std::string good = good_writer().bytes();
  for (std::size_t length = 1; length < good.size(); ++length) {
    const auto f = open_bytes(good.substr(0, length));
    ASSERT_FALSE(f.is_ok()) << "accepted a file cut to " << length << " of " << good.size();
    EXPECT_EQ(f.status().code(), StatusCode::kParseError) << f.status().to_string();
  }
}

TEST_F(GgufTest, RejectsBadHeader) {
  GgufWriter w = good_writer();
  w.magic = "GGUG";
  expect_parse_error(w.bytes(), "magic");

  w = good_writer();
  w.version = 1;
  expect_parse_error(w.bytes(), "version 1 is not supported");

  w.version = 4;
  expect_parse_error(w.bytes(), "version 4 is not supported");

  w.version = 3u << 24;
  expect_parse_error(w.bytes(), "big-endian");
}

TEST_F(GgufTest, RejectsBadMetadata) {
  GgufWriter w;
  w.add<std::uint32_t>("k", type::kU32, 1);
  w.add<std::uint32_t>("k", type::kU32, 2);
  expect_parse_error(w.bytes(), "duplicate key k");

  w = GgufWriter();
  w.add<std::uint32_t>("", type::kU32, 1);
  expect_parse_error(w.bytes(), "empty key");

  w = GgufWriter();
  w.add<std::uint32_t>("k", 13, 1);
  expect_parse_error(w.bytes(), "13 is not a GGUF value type");

  w = GgufWriter();
  w.add<std::uint8_t>("k", type::kBool, 2);
  expect_parse_error(w.bytes(), "not 0 or 1");

  w = GgufWriter();
  w.add_array<std::uint8_t>("k", type::kBool, {0, 1, 7});
  expect_parse_error(w.bytes(), "not 0 or 1");

  w = GgufWriter();
  w.add_raw("k", type::kArray, le_bytes(type::kArray) + le_bytes<std::uint64_t>(0));
  expect_parse_error(w.bytes(), "arrays of arrays");

  w = GgufWriter();
  w.add_raw("k", type::kArray, le_bytes(type::kU64) + le_bytes<std::uint64_t>(1ull << 61));
  expect_parse_error(w.bytes(), "runs past the end of the file");

  w = GgufWriter();
  w.add_raw("k", type::kString, le_bytes<std::uint64_t>(~0ull));
  expect_parse_error(w.bytes(), "string value needs");
}

TEST_F(GgufTest, RejectsBadAlignment) {
  GgufWriter w;
  w.add<std::uint32_t>("general.alignment", type::kU32, 48);
  expect_parse_error(w.bytes(), "not a power of two");

  w = GgufWriter();
  w.add<std::uint32_t>("general.alignment", type::kU32, 0);
  expect_parse_error(w.bytes(), "not a power of two");

  w = GgufWriter();
  w.add<std::uint64_t>("general.alignment", type::kU64, 32);
  expect_parse_error(w.bytes(), "general.alignment is UINT64, not UINT32");
}

TEST_F(GgufTest, RejectsBadTensorDescriptors) {
  GgufWriter w;
  w.add_tensor("t", 4, {32}, filled(18, 't'));
  expect_parse_error(w.bytes(), "type id 4 is not a ggml type");

  w = GgufWriter();
  w.add_tensor("t", kIQ3_XXS, {100, 1}, filled(98, 't'));
  expect_parse_error(w.bytes(), "ne0 100 is not a multiple of the IQ3_XXS block of 256");

  w = GgufWriter();
  w.add_tensor("t", kF32, {1, 1, 1, 1, 1}, filled(4, 't'));
  expect_parse_error(w.bytes(), "rank 5 exceeds 4");

  w = GgufWriter();
  w.add_tensor("t", kF32, {1ull << 63}, "");
  expect_parse_error(w.bytes(), "negative as int64");

  w = GgufWriter();
  w.add_tensor("t", kF32, {1ull << 40, 1ull << 30}, "");
  expect_parse_error(w.bytes(), "element count overflows int64");

  w = GgufWriter();
  w.add_tensor(std::string(64, 'n'), kF32, {1}, filled(4, 't'));
  expect_parse_error(w.bytes(), "longer than 63 bytes");

  w = GgufWriter();
  w.add_tensor("t", kF32, {1}, filled(4, 't'));
  w.add_tensor("t", kF32, {1}, filled(4, 't'));
  expect_parse_error(w.bytes(), "duplicate tensor name t");
}

TEST_F(GgufTest, RejectsBadLayout) {
  GgufWriter w;
  w.add_tensor("a", kF32, {3}, filled(12, 'a'));
  w.add_tensor("b", kF32, {3}, filled(12, 'b'), 16);
  expect_parse_error(w.bytes(), "tensor b is at data offset 16 but the layout puts it at 32");

  w = GgufWriter();
  w.add_tensor("a", kF32, {3}, filled(12, 'a'));
  w.add_tensor("b", kF32, {3}, filled(12, 'b'), 0);
  expect_parse_error(w.bytes(), "tensor b is at data offset 0 but the layout puts it at 32");

  // The descriptor claims more data than the file holds.
  w = GgufWriter();
  w.add_tensor("a", kF32, {16}, filled(12, 'a'));
  expect_parse_error(w.bytes(), "past the data section");
}

} // namespace
} // namespace cookillm
