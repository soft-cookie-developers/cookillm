#include "core/half.hpp"
#include "core/host_backend.hpp"
#include "kernels/attention.hpp"
#include "kernels/elementwise.hpp"

#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

template <typename T> TensorView view(std::vector<T>& data, DType dtype, Dims shape) {
  return TensorView::contiguous(data.data(), dtype, shape, Device::kHost).value();
}

std::vector<std::uint16_t> random_bf16(std::size_t count, std::mt19937& generator) {
  std::normal_distribution<float> normal;
  std::vector<std::uint16_t> bits(count);
  for (auto& b : bits) {
    b = float_to_bf16_bits(normal(generator));
  }
  return bits;
}

TEST(WriteKvCache, PlacesTokensInTheirSlotsAndSkipsPadding) {
  HostBackend backend;
  // 3 blocks of 2 slots, 1 head of 2 values.
  std::vector<std::uint16_t> k_cache(12, 0);
  std::vector<std::uint16_t> v_cache(12, 0);
  std::vector<std::uint16_t> k = {1, 2, 3, 4, 5, 6};
  std::vector<std::uint16_t> v = {7, 8, 9, 10, 11, 12};
  std::vector<std::int32_t> slots = {5, -1, 0};
  ASSERT_TRUE(write_kv_cache(backend, view(k_cache, DType::kBF16, {3, 2, 1, 2}),
                             view(v_cache, DType::kBF16, {3, 2, 1, 2}),
                             view(k, DType::kBF16, {3, 1, 2}), view(v, DType::kBF16, {3, 1, 2}),
                             view(slots, DType::kI32, {3}))
                  .is_ok());
  EXPECT_EQ(k_cache, (std::vector<std::uint16_t>{5, 6, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2}));
  EXPECT_EQ(v_cache, (std::vector<std::uint16_t>{11, 12, 0, 0, 0, 0, 0, 0, 0, 0, 7, 8}));

  slots = {6, 0, 0};
  EXPECT_EQ(write_kv_cache(backend, view(k_cache, DType::kBF16, {3, 2, 1, 2}),
                           view(v_cache, DType::kBF16, {3, 2, 1, 2}),
                           view(k, DType::kBF16, {3, 1, 2}), view(v, DType::kBF16, {3, 1, 2}),
                           view(slots, DType::kI32, {3}))
                .message(),
            "write_kv_cache: slot 6 is beyond the cache's 6");
}

TEST(PagedAttentionDecode, MatchesPlainAttentionThroughScrambledBlocks) {
  HostBackend backend;
  std::mt19937 generator(7);
  // Two sequences of 7 and 3 tokens, 4 query heads over 2 cache heads of 8 values, blocks of 2.
  constexpr int kHeads = 4, kKvHeads = 2, kDim = 8, kBlock = 2, kBlocks = 6, kMaxBlocks = 4;
  const std::vector<int> lengths = {7, 3};
  std::vector<std::int32_t> tables = {5, 0, 3, 1, /**/ 2, 4, -1, -1};
  std::vector<std::uint16_t> k_cache = random_bf16(kBlocks * kBlock * kKvHeads * kDim, generator);
  std::vector<std::uint16_t> v_cache = random_bf16(kBlocks * kBlock * kKvHeads * kDim, generator);
  std::vector<std::uint16_t> q = random_bf16(2 * kHeads * kDim, generator);
  std::vector<std::int32_t> context_lens(lengths.begin(), lengths.end());
  std::vector<std::uint16_t> out(q.size());
  const float scale = 1.0f / std::sqrt(static_cast<float>(kDim));
  ASSERT_TRUE(paged_attention_decode(backend, view(out, DType::kBF16, {2, kHeads, kDim}),
                                     view(q, DType::kBF16, {2, kHeads, kDim}),
                                     view(k_cache, DType::kBF16, {kBlocks, kBlock, kKvHeads, kDim}),
                                     view(v_cache, DType::kBF16, {kBlocks, kBlock, kKvHeads, kDim}),
                                     view(tables, DType::kI32, {2, kMaxBlocks}),
                                     view(context_lens, DType::kI32, {2}), scale)
                  .is_ok());

  for (int s = 0; s < 2; ++s) {
    for (int h = 0; h < kHeads; ++h) {
      const int kv = h / (kHeads / kKvHeads);
      auto at = [&](const std::vector<std::uint16_t>& cache, int i, int d) {
        const int block = tables[static_cast<std::size_t>(s * kMaxBlocks + i / kBlock)];
        return static_cast<double>(bf16_bits_to_float(cache[static_cast<std::size_t>(
            ((block * kBlock + i % kBlock) * kKvHeads + kv) * kDim + d)]));
      };
      std::vector<double> weights;
      double total = 0.0;
      for (int i = 0; i < lengths[static_cast<std::size_t>(s)]; ++i) {
        double dot = 0.0;
        for (int d = 0; d < kDim; ++d) {
          dot += bf16_bits_to_float(q[static_cast<std::size_t>((s * kHeads + h) * kDim + d)]) *
                 at(k_cache, i, d);
        }
        weights.push_back(std::exp(dot * scale));
        total += weights.back();
      }
      for (int d = 0; d < kDim; ++d) {
        double expected = 0.0;
        for (std::size_t i = 0; i < weights.size(); ++i) {
          expected += weights[i] / total * at(v_cache, static_cast<int>(i), d);
        }
        const float got =
            bf16_bits_to_float(out[static_cast<std::size_t>((s * kHeads + h) * kDim + d)]);
        EXPECT_NEAR(got, expected, std::abs(expected) / 128 + 1e-6) << s << " " << h << " " << d;
      }
    }
  }
}

TEST(PagedAttentionDecode, ReportsLengthsAndBlocksOutsideTheCache) {
  HostBackend backend;
  std::vector<std::uint16_t> cache(2 * 2 * 1 * 4);
  std::vector<std::uint16_t> q(4);
  std::vector<std::uint16_t> out(4);
  std::vector<std::int32_t> tables = {0, 1};
  std::vector<std::int32_t> lengths = {5};
  auto run = [&]() {
    return paged_attention_decode(
        backend, view(out, DType::kBF16, {1, 1, 4}), view(q, DType::kBF16, {1, 1, 4}),
        view(cache, DType::kBF16, {2, 2, 1, 4}), view(cache, DType::kBF16, {2, 2, 1, 4}),
        view(tables, DType::kI32, {1, 2}), view(lengths, DType::kI32, {1}), 1.0f);
  };
  EXPECT_EQ(run().message(),
            "paged_attention_decode: context length 5 of sequence 0 is outside 1..4");
  lengths = {3};
  tables = {0, 2};
  EXPECT_EQ(run().message(), "paged_attention_decode: block 2 of sequence 0 is outside the cache");
}

TEST(SigmoidGateMul, RoundsTheSigmoidThenTheProduct) {
  HostBackend backend;
  // The gate is the second half of each row of a [2, 4] buffer.
  std::vector<std::uint16_t> wide;
  for (const float v : {9.0f, 9.0f, 0.0f, 2.0f, 9.0f, 9.0f, -1.0f, 30.0f}) {
    wide.push_back(float_to_bf16_bits(v));
  }
  std::vector<std::uint16_t> x;
  for (const float v : {4.0f, 3.0f, 1.0f, -2.0f}) {
    x.push_back(float_to_bf16_bits(v));
  }
  const TensorView gate =
      TensorView::strided(wide.data() + 2, DType::kBF16, {2, 2}, {4, 1}, Device::kHost).value();
  ASSERT_TRUE(
      sigmoid_gate_mul(backend, view(x, DType::kBF16, {2, 2}), view(x, DType::kBF16, {2, 2}), gate)
          .is_ok());
  auto expected = [](float value, float z) {
    const float sigmoid = bf16_bits_to_float(float_to_bf16_bits(1.0f / (1.0f + std::exp(-z))));
    return float_to_bf16_bits(value * sigmoid);
  };
  EXPECT_EQ(bf16_bits_to_float(x[0]), 2.0f);
  EXPECT_EQ(x[1], expected(3.0f, 2.0f));
  EXPECT_EQ(x[2], expected(1.0f, -1.0f));
  EXPECT_EQ(bf16_bits_to_float(x[3]), -2.0f);
}

} // namespace
} // namespace cookillm
