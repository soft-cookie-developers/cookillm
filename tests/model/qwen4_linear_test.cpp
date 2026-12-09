// Stacked weight matrices: one matrix whose rows are several checkpoint tensors' rows in order,
// whose product holds each tensor's product side by side, computed as that tensor's own.

#include "core/half.hpp"
#include "core/host_backend.hpp"
#include "io/gguf_checkpoint.hpp"
#include "io/gguf_writer.hpp"
#include "model/qwen4/linear.hpp"
#include "support/temp_dir.hpp"

#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm::qwen4 {
namespace {

using cookillm::testing::GgufWriter;
using cookillm::testing::TempDir;

constexpr std::uint32_t kF32Type = 0;
constexpr std::uint32_t kBf16Type = 30;
constexpr std::int64_t kCols = 64;

std::vector<float> random_values(std::size_t count, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<float> values(count);
  for (float& v : values) {
    v = normal(rng);
  }
  return values;
}

std::string bf16_bytes(const std::vector<float>& values) {
  std::string bytes(values.size() * 2, '\0');
  for (std::size_t i = 0; i < values.size(); ++i) {
    const std::uint16_t bits = float_to_bf16_bits(values[i]);
    std::memcpy(bytes.data() + 2 * i, &bits, 2);
  }
  return bytes;
}

class StackedMatrix : public ::testing::Test {
protected:
  void SetUp() override {
    GgufWriter w;
    w.add_tensor("a", kBf16Type, {kCols, 3}, bf16_bytes(random_values(3 * kCols, 1)));
    w.add_tensor("b", kBf16Type, {kCols, 5}, bf16_bytes(random_values(5 * kCols, 2)));
    const std::vector<float> c = random_values(2 * kCols, 3);
    w.add_tensor("c", kF32Type, {kCols, 2},
                 std::string(reinterpret_cast<const char*>(c.data()), c.size() * sizeof(float)));
    dir_.write("m.gguf", w.bytes());
    checkpoint_ = GgufCheckpoint::open(dir_.file("m.gguf")).value();
  }

  // x (F32 [2, kCols]) times the matrix transposed.
  std::vector<float> product(const Matrix& m) {
    std::vector<float> x = random_values(2 * kCols, 9);
    std::vector<float> out(static_cast<std::size_t>(2 * m.rows));
    const TensorView in =
        TensorView::contiguous(x.data(), DType::kF32, Dims({2, kCols}), Device::kHost).value();
    const TensorView o =
        TensorView::contiguous(out.data(), DType::kF32, Dims({2, m.rows}), Device::kHost).value();
    EXPECT_TRUE(linear(backend_, arena_, o, in, m).is_ok());
    return out;
  }

  TempDir dir_;
  GgufCheckpoint checkpoint_;
  HostBackend backend_;
  DeviceArena arena_ = DeviceArena::create(backend_.allocator(), std::size_t{1} << 20).value();
};

TEST_F(StackedMatrix, HoldsEachTensorsProductSideBySide) {
  const StackedPart parts[] = {{"a", 3}, {"b", 5}};
  const Matrix stacked = load_stacked(backend_, arena_, checkpoint_, parts, kCols).value();
  EXPECT_EQ(stacked.rows, 8);
  EXPECT_EQ(stacked.cols, kCols);
  EXPECT_EQ(stacked.type, GgmlType::kBF16);
  const Matrix a = load_matrix(backend_, arena_, checkpoint_, "a", 3, kCols).value();
  const Matrix b = load_matrix(backend_, arena_, checkpoint_, "b", 5, kCols).value();
  const std::vector<float> all = product(stacked);
  const std::vector<float> first = product(a);
  const std::vector<float> second = product(b);
  for (std::int64_t t = 0; t < 2; ++t) {
    for (std::int64_t r = 0; r < 3; ++r) {
      EXPECT_EQ(all[static_cast<std::size_t>(t * 8 + r)],
                first[static_cast<std::size_t>(t * 3 + r)]);
    }
    for (std::int64_t r = 0; r < 5; ++r) {
      EXPECT_EQ(all[static_cast<std::size_t>(t * 8 + 3 + r)],
                second[static_cast<std::size_t>(t * 5 + r)]);
    }
  }
}

TEST_F(StackedMatrix, RefusesMixedTypesAndWrongShapes) {
  const StackedPart mixed[] = {{"a", 3}, {"c", 2}};
  const Result<Matrix> m = load_stacked(backend_, arena_, checkpoint_, mixed, kCols);
  ASSERT_FALSE(m.is_ok());
  EXPECT_NE(m.status().message().find("shares one type"), std::string::npos)
      << m.status().to_string();
  const StackedPart wrong[] = {{"a", 4}};
  EXPECT_FALSE(load_stacked(backend_, arena_, checkpoint_, wrong, kCols).is_ok());
  EXPECT_FALSE(load_stacked(backend_, arena_, checkpoint_, {}, kCols).is_ok());
}

} // namespace
} // namespace cookillm::qwen4
