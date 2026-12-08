#include "gguf_writer.hpp"
#include "io/gguf_checkpoint.hpp"
#include "support/temp_dir.hpp"

#include <string>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

using testing::GgufWriter;
using testing::TempDir;
namespace type = testing::gguf_type;

constexpr std::uint32_t kF32 = 0;

// One file of a split model: its split keys and one F32 [1] tensor per name.
GgufWriter shard(std::uint16_t number, std::uint16_t count, std::int32_t total,
                 const std::vector<std::string>& tensors) {
  GgufWriter w;
  w.add<std::uint16_t>("split.no", type::kU16, number);
  w.add<std::uint16_t>("split.count", type::kU16, count);
  w.add<std::int32_t>("split.tensors.count", type::kI32, total);
  for (const std::string& name : tensors) {
    w.add_tensor(name, kF32, {1}, std::string(4, name[0]));
  }
  return w;
}

class GgufCheckpointTest : public ::testing::Test {
protected:
  void write(const std::string& name, const GgufWriter& w) { dir_.write(name, w.bytes()); }

  void expect_error(const std::string& first, StatusCode code, const std::string& fragment) {
    const auto checkpoint = GgufCheckpoint::open(dir_.file(first));
    ASSERT_FALSE(checkpoint.is_ok()) << "expected an error mentioning: " << fragment;
    EXPECT_EQ(checkpoint.status().code(), code) << checkpoint.status().to_string();
    EXPECT_NE(checkpoint.status().message().find(fragment), std::string::npos)
        << checkpoint.status().to_string();
  }

  TempDir dir_;
};

TEST_F(GgufCheckpointTest, MergesSplitFiles) {
  write("m-00001-of-00002.gguf", shard(0, 2, 3, {"c", "a"}));
  write("m-00002-of-00002.gguf", shard(1, 2, 3, {"b"}));
  auto opened = GgufCheckpoint::open(dir_.file("m-00001-of-00002.gguf"));
  ASSERT_TRUE(opened.is_ok()) << opened.status().to_string();
  const GgufCheckpoint& c = opened.value();

  ASSERT_EQ(c.shards().size(), 2u);
  EXPECT_EQ(c.shards()[1].path(), dir_.file("m-00002-of-00002.gguf"));
  ASSERT_EQ(c.tensors().size(), 3u);
  EXPECT_EQ(c.tensors()[0].info->name, "a");
  EXPECT_EQ(c.tensors()[1].info->name, "b");
  EXPECT_EQ(c.tensors()[1].shard, &c.shards()[1]);
  EXPECT_EQ(c.tensors()[2].info->name, "c");
  EXPECT_EQ(c.find("b").shard, &c.shards()[1]);
  EXPECT_EQ(c.find("z").info, nullptr);
}

TEST_F(GgufCheckpointTest, OpensUnsplitFile) {
  GgufWriter w;
  w.add_tensor("x", kF32, {1}, "xxxx");
  write("model.gguf", w);
  auto c = GgufCheckpoint::open(dir_.file("model.gguf"));
  ASSERT_TRUE(c.is_ok()) << c.status().to_string();
  EXPECT_EQ(c.value().shards().size(), 1u);
  EXPECT_EQ(c.value().tensors().size(), 1u);
}

TEST_F(GgufCheckpointTest, RejectsOpeningALaterFile) {
  write("m-00001-of-00002.gguf", shard(0, 2, 2, {"a"}));
  write("m-00002-of-00002.gguf", shard(1, 2, 2, {"b"}));
  expect_error("m-00002-of-00002.gguf", StatusCode::kInvalidArgument, "open the first one");
}

TEST_F(GgufCheckpointTest, RejectsFirstFileWithoutSplitName) {
  write("model.gguf", shard(0, 2, 2, {"a"}));
  expect_error("model.gguf", StatusCode::kInvalidArgument, "must end in -00001-of-00002.gguf");
}

TEST_F(GgufCheckpointTest, RejectsMissingFile) {
  write("m-00001-of-00002.gguf", shard(0, 2, 2, {"a"}));
  const auto c = GgufCheckpoint::open(dir_.file("m-00001-of-00002.gguf"));
  ASSERT_FALSE(c.is_ok());
  EXPECT_NE(c.status().message().find("m-00002-of-00002.gguf"), std::string::npos)
      << c.status().to_string();
}

TEST_F(GgufCheckpointTest, RejectsDisagreeingSplitKeys) {
  write("m-00001-of-00002.gguf", shard(0, 2, 2, {"a"}));
  write("m-00002-of-00002.gguf", shard(0, 2, 2, {"b"}));
  expect_error("m-00001-of-00002.gguf", StatusCode::kParseError, "split.no is 0, expected 1");

  write("m-00002-of-00002.gguf", shard(1, 3, 2, {"b"}));
  expect_error("m-00001-of-00002.gguf", StatusCode::kParseError, "split.count is 3, expected 2");

  write("m-00002-of-00002.gguf", shard(1, 2, 5, {"b"}));
  expect_error("m-00001-of-00002.gguf", StatusCode::kParseError,
               "split.tensors.count is 5, expected 2");
}

TEST_F(GgufCheckpointTest, RejectsWrongTensorTotal) {
  write("m-00001-of-00002.gguf", shard(0, 2, 3, {"a"}));
  write("m-00002-of-00002.gguf", shard(1, 2, 3, {"b"}));
  expect_error("m-00001-of-00002.gguf", StatusCode::kParseError,
               "split.tensors.count is 3 but the files hold 2");
}

TEST_F(GgufCheckpointTest, RejectsTensorInTwoFiles) {
  write("m-00001-of-00002.gguf", shard(0, 2, 2, {"a"}));
  write("m-00002-of-00002.gguf", shard(1, 2, 2, {"a"}));
  expect_error("m-00001-of-00002.gguf", StatusCode::kParseError, "tensor a is in both");
}

TEST(GgufShardPath, FollowsLlamaCppNaming) {
  EXPECT_EQ(gguf_shard_path("/d/m-00001-of-00012.gguf", 11, 12).value(),
            "/d/m-00012-of-00012.gguf");
  EXPECT_EQ(gguf_shard_path("/d/m-00002-of-00012.gguf", 0, 12).status().code(),
            StatusCode::kInvalidArgument);
  EXPECT_EQ(gguf_shard_path("-00001-of-00002.gguf", 1, 2).status().code(),
            StatusCode::kInvalidArgument);
}

} // namespace
} // namespace cookillm
