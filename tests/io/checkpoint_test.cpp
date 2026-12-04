#include "io/checkpoint.hpp"
#include "safetensors_writer.hpp"
#include "support/temp_dir.hpp"

#include <string>
#include <utility>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

using testing::safetensors_bytes;
using testing::TempDir;

// One I8 tensor of `size` bytes called `name`.
std::string one_tensor_file(const std::string& name, int size) {
  const std::string header = R"({")" + name + R"(":{"dtype":"I8","shape":[)" +
                             std::to_string(size) + R"(],"data_offsets":[0,)" +
                             std::to_string(size) + "]}}";
  return safetensors_bytes(header, std::string(static_cast<std::size_t>(size), 'x'));
}

class CheckpointTest : public ::testing::Test {
protected:
  void write_two_shards() {
    dir_.write("model-00001-of-00002.safetensors", one_tensor_file("layers.0.w", 4));
    dir_.write("model-00002-of-00002.safetensors", one_tensor_file("layers.1.w", 2));
    dir_.write("model_extra_tensors.safetensors", one_tensor_file("mtp.w", 3));
  }

  void write_index(const std::string& weight_map) {
    dir_.write("model.safetensors.index.json",
               R"({"metadata":{"total_size":9},"weight_map":)" + weight_map + "}");
  }

  TempDir dir_;
};

TEST_F(CheckpointTest, OpensEveryShardTheIndexNames) {
  write_two_shards();
  write_index(R"({"layers.0.w":"model-00001-of-00002.safetensors",)"
              R"("layers.1.w":"model-00002-of-00002.safetensors",)"
              R"("mtp.w":"model_extra_tensors.safetensors"})");

  auto checkpoint = ShardedCheckpoint::open(dir_.path());
  ASSERT_TRUE(checkpoint.is_ok()) << checkpoint.status().to_string();
  const ShardedCheckpoint& c = checkpoint.value();
  EXPECT_EQ(c.shards().size(), 3u);
  ASSERT_EQ(c.tensors().size(), 3u);
  EXPECT_EQ(c.tensors()[0].info->name, "layers.0.w");
  EXPECT_EQ(c.tensors()[2].info->name, "mtp.w");

  const CheckpointTensor mtp = c.find("mtp.w");
  ASSERT_NE(mtp.info, nullptr);
  EXPECT_EQ(mtp.info->nbytes(), 3u);
  EXPECT_NE(mtp.shard->path().find("model_extra_tensors"), std::string::npos);
  EXPECT_EQ(c.find("absent").info, nullptr);
}

TEST_F(CheckpointTest, PointersSurviveMovingTheCheckpoint) {
  write_two_shards();
  write_index(R"({"layers.0.w":"model-00001-of-00002.safetensors",)"
              R"("layers.1.w":"model-00002-of-00002.safetensors",)"
              R"("mtp.w":"model_extra_tensors.safetensors"})");
  ShardedCheckpoint original = ShardedCheckpoint::open(dir_.path()).value();
  ShardedCheckpoint moved = std::move(original);
  const CheckpointTensor t = moved.find("layers.1.w");
  ASSERT_NE(t.info, nullptr);
  EXPECT_EQ(t.shard, &moved.shards()[1]);
  EXPECT_EQ(t.shard->data(*t.info).size(), 2u);
}

TEST_F(CheckpointTest, FallsBackToASingleModelFile) {
  dir_.write("model.safetensors", one_tensor_file("w", 5));
  auto checkpoint = ShardedCheckpoint::open(dir_.path());
  ASSERT_TRUE(checkpoint.is_ok()) << checkpoint.status().to_string();
  EXPECT_EQ(checkpoint.value().tensors().size(), 1u);
}

TEST_F(CheckpointTest, FailsWithoutIndexOrModelFile) {
  EXPECT_EQ(ShardedCheckpoint::open(dir_.path()).status().code(), StatusCode::kNotFound);
}

TEST_F(CheckpointTest, FailsWhenAShardIsMissing) {
  dir_.write("model-00001-of-00002.safetensors", one_tensor_file("layers.0.w", 4));
  write_index(R"({"layers.0.w":"model-00001-of-00002.safetensors",)"
              R"("layers.1.w":"model-00002-of-00002.safetensors"})");
  EXPECT_EQ(ShardedCheckpoint::open(dir_.path()).status().code(), StatusCode::kIoError);
}

TEST_F(CheckpointTest, FailsWhenTheIndexPlacesATensorInTheWrongShard) {
  write_two_shards();
  write_index(R"({"layers.0.w":"model-00002-of-00002.safetensors",)"
              R"("layers.1.w":"model-00001-of-00002.safetensors",)"
              R"("mtp.w":"model_extra_tensors.safetensors"})");
  const auto status = ShardedCheckpoint::open(dir_.path()).status();
  EXPECT_EQ(status.code(), StatusCode::kParseError);
  EXPECT_NE(status.message().find("index places it in"), std::string::npos) << status.message();
}

TEST_F(CheckpointTest, FailsWhenAShardHoldsAnUnindexedTensor) {
  write_two_shards();
  write_index(R"({"layers.0.w":"model-00001-of-00002.safetensors",)"
              R"("mtp.w":"model_extra_tensors.safetensors"})");
  // layers.1.w's shard is not named by the index, so it is never opened; add a second tensor to an
  // indexed shard instead.
  dir_.write("model-00001-of-00002.safetensors",
             safetensors_bytes(R"({"layers.0.w":{"dtype":"I8","shape":[4],"data_offsets":[0,4]},)"
                               R"("stray":{"dtype":"I8","shape":[1],"data_offsets":[4,5]}})",
                               "xxxxx"));
  const auto status = ShardedCheckpoint::open(dir_.path()).status();
  EXPECT_EQ(status.code(), StatusCode::kParseError);
  EXPECT_NE(status.message().find("does not list"), std::string::npos) << status.message();
}

TEST_F(CheckpointTest, FailsWhenTheIndexListsATensorNoShardHolds) {
  write_two_shards();
  write_index(R"({"layers.0.w":"model-00001-of-00002.safetensors",)"
              R"("layers.1.w":"model-00002-of-00002.safetensors",)"
              R"("ghost":"model-00002-of-00002.safetensors",)"
              R"("mtp.w":"model_extra_tensors.safetensors"})");
  const auto status = ShardedCheckpoint::open(dir_.path()).status();
  EXPECT_EQ(status.code(), StatusCode::kParseError);
  EXPECT_NE(status.message().find("ghost"), std::string::npos) << status.message();
}

TEST_F(CheckpointTest, RejectsShardNamesOutsideTheDirectory) {
  write_index(R"({"w":"../elsewhere.safetensors"})");
  EXPECT_EQ(ShardedCheckpoint::open(dir_.path()).status().code(), StatusCode::kParseError);
}

TEST_F(CheckpointTest, RejectsAMalformedIndex) {
  dir_.write("model.safetensors.index.json", R"({"metadata":{}})");
  EXPECT_EQ(ShardedCheckpoint::open(dir_.path()).status().code(), StatusCode::kParseError);
  dir_.write("model.safetensors.index.json", "{oops");
  EXPECT_EQ(ShardedCheckpoint::open(dir_.path()).status().code(), StatusCode::kParseError);
}

} // namespace
} // namespace cookillm
