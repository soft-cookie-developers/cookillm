// The QSA indexer on the host against direct statements of llama.cpp's qwen4exp computation:
// pooled keys, the dense selection below the budget, the top blocks and the tail above it, and
// attention restricted to the selected positions.

#include "core/half.hpp"
#include "core/host_backend.hpp"
#include "kernels/attention_f16kv.hpp"
#include "kernels/qsa_indexer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

constexpr std::int64_t kDim = kQsaIndexerDim;
constexpr int kRatio = 4;

template <typename T> TensorView view(std::vector<T>& data, DType dtype, Dims shape) {
  return TensorView::contiguous(data.data(), dtype, shape, Device::kHost).value();
}

std::vector<float> random_values(std::size_t count, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<float> values(count);
  for (float& v : values) {
    v = normal(rng);
  }
  return values;
}

float rounded(float f) {
  return f16_bits_to_float(float_to_f16_bits(f));
}

TEST(QsaIndexer, PoolsACompleteBlockIntoItsLastRow) {
  HostBackend backend;
  const std::int64_t capacity = 8, rotary = 64;
  const float eps = 1e-6f, base = 1e7f;
  std::vector<std::uint16_t> cache(static_cast<std::size_t>(capacity * 2 * kDim), 0);
  const TensorView cache_view = view(cache, DType::kF16, Dims({1, capacity, 2, kDim}));
  std::vector<float> norm = random_values(kDim, 1);
  std::vector<std::vector<float>> keys;
  std::vector<std::int32_t> slot = {0};
  for (std::int32_t p = 0; p < 8; ++p) {
    keys.push_back(random_values(kDim, 10 + p));
    std::vector<std::int32_t> position = {p};
    ASSERT_TRUE(qsa_write_keys(backend, cache_view, view(keys.back(), DType::kF32, Dims({1, kDim})),
                               view(slot, DType::kI32, Dims({1})),
                               view(position, DType::kI32, Dims({1})),
                               view(norm, DType::kF32, Dims({1, kDim})), eps, kRatio, rotary, base)
                    .is_ok());
  }
  for (std::int64_t p = 0; p < 8; ++p) {
    for (std::int64_t i = 0; i < kDim; ++i) {
      ASSERT_EQ(cache[static_cast<std::size_t>(p * 2 * kDim + i)],
                float_to_f16_bits(keys[static_cast<std::size_t>(p)][static_cast<std::size_t>(i)]));
    }
  }
  // Block 1 (positions 4 to 7): mean of the f16 raw keys, RMS norm, rotation to position 4.
  std::vector<double> pooled(kDim);
  double squares = 0.0;
  for (std::int64_t i = 0; i < kDim; ++i) {
    double sum = 0.0;
    for (std::size_t p = 4; p < 8; ++p) {
      sum += rounded(keys[p][static_cast<std::size_t>(i)]);
    }
    pooled[static_cast<std::size_t>(i)] = sum / 4.0;
    squares += sum / 4.0 * sum / 4.0;
  }
  const double inv = 1.0 / std::sqrt(squares / kDim + eps);
  for (std::int64_t i = 0; i < kDim; ++i) {
    pooled[static_cast<std::size_t>(i)] *= inv * norm[static_cast<std::size_t>(i)];
  }
  std::vector<double> want = pooled;
  for (std::int64_t i = 0; i < rotary / 2; ++i) {
    const double theta = 4.0 * std::pow(static_cast<double>(base), -2.0 * i / rotary);
    const double x0 = pooled[static_cast<std::size_t>(i)];
    const double x1 = pooled[static_cast<std::size_t>(i + rotary / 2)];
    want[static_cast<std::size_t>(i)] = x0 * std::cos(theta) - x1 * std::sin(theta);
    want[static_cast<std::size_t>(i + rotary / 2)] = x0 * std::sin(theta) + x1 * std::cos(theta);
  }
  for (std::int64_t i = 0; i < kDim; ++i) {
    const float got = f16_bits_to_float(cache[static_cast<std::size_t>((7 * 2 + 1) * kDim + i)]);
    ASSERT_NEAR(got, want[static_cast<std::size_t>(i)],
                2e-3 * std::abs(want[static_cast<std::size_t>(i)]) + 1e-4)
        << "value " << i;
  }
  // Position 6 completes no block: its pooled half stays untouched.
  for (std::int64_t i = 0; i < kDim; ++i) {
    EXPECT_EQ(cache[static_cast<std::size_t>((6 * 2 + 1) * kDim + i)], 0);
  }
}

// A cache whose block b pooled key is `pooled[b]`, and a query of one head: scores follow the dot
// products, which the test chooses.
struct Selection {
  std::vector<std::int32_t> positions;
  std::int32_t count = 0;
};

Selection select(std::vector<std::uint16_t>& cache, std::int64_t capacity, std::vector<float>& q,
                 std::int32_t position, std::int64_t top_k) {
  HostBackend backend;
  const std::int64_t width = qsa_selection_width(top_k, kRatio);
  std::vector<std::int32_t> selected(static_cast<std::size_t>(width), -1);
  std::vector<std::int32_t> counts(1);
  std::vector<std::int32_t> slot = {0};
  std::vector<std::int32_t> pos = {position};
  std::vector<std::uint8_t> workspace(
      static_cast<std::size_t>(qsa_select_workspace_bytes(1, capacity, kRatio)));
  EXPECT_TRUE(
      qsa_select(backend, view(selected, DType::kI32, Dims({1, width})),
                 view(counts, DType::kI32, Dims({1})), view(q, DType::kF32, Dims({1, 1, kDim})),
                 view(cache, DType::kF16, Dims({1, capacity, 2, kDim})),
                 view(slot, DType::kI32, Dims({1})), view(pos, DType::kI32, Dims({1})), kRatio,
                 top_k, 0.5f,
                 view(workspace, DType::kU8, Dims({static_cast<std::int64_t>(workspace.size())})))
          .is_ok());
  selected.resize(static_cast<std::size_t>(std::max(counts[0], 0)));
  return Selection{selected, counts[0]};
}

TEST(QsaIndexer, SelectsEveryPositionWithinTheBudgetAndTheTopBlocksPastIt) {
  const std::int64_t capacity = 30, top_k = 8; // two blocks; the cache ends inside a block
  std::vector<std::uint16_t> cache(static_cast<std::size_t>(capacity * 2 * kDim), 0);
  // Block b's pooled key is (s_b, 0, 0, ...) and q is (1, 0, ...): its score is relu(s_b) / 2.
  const std::vector<float> s = {0.5f, 3.0f, -1.0f, 2.0f, 3.0f, -2.0f};
  for (std::size_t b = 0; b < s.size(); ++b) {
    cache[((b * kRatio + kRatio - 1) * 2 + 1) * kDim] = float_to_f16_bits(s[b]);
  }
  std::vector<float> q(kDim, 0.0f);
  q[0] = 1.0f;

  // Position 9: two complete blocks and a tail of two, all within the budget.
  Selection dense = select(cache, capacity, q, 9, top_k);
  std::vector<std::int32_t> all(10);
  std::iota(all.begin(), all.end(), 0);
  EXPECT_EQ(dense.positions, all);

  // Position 21: five blocks; blocks 1 and 4 score 1.5, the top two; then the tail 20, 21.
  Selection sparse = select(cache, capacity, q, 21, top_k);
  EXPECT_EQ(sparse.positions, (std::vector<std::int32_t>{4, 5, 6, 7, 16, 17, 18, 19, 20, 21}));

  // Position 23 completes block 5: no tail. Block 3 (score 1) loses to blocks 1 and 4.
  Selection complete = select(cache, capacity, q, 23, top_k);
  EXPECT_EQ(complete.positions, (std::vector<std::int32_t>{4, 5, 6, 7, 16, 17, 18, 19}));

  // Blocks 2 and 5 score 0 after the rectifier, as do blocks past those set; with a budget of
  // five blocks the cut falls among the zeros and the lowest of them, block 2, is taken.
  std::fill(q.begin(), q.end(), 0.0f);
  q[0] = 1.0f;
  Selection ties = select(cache, capacity, q, 27, 20);
  EXPECT_EQ(ties.count, 5 * kRatio);
  EXPECT_EQ(ties.positions, (std::vector<std::int32_t>{0,  1,  2,  3,  4,  5,  6,  7,  8,  9,
                                                       10, 11, 12, 13, 14, 15, 16, 17, 18, 19}));
}

TEST(QsaIndexer, AttentionReadsOnlyTheSelectedPositions) {
  HostBackend backend;
  const std::int64_t capacity = 16, heads = 2, kv_heads = 1, dim = 32;
  const Dims cache_shape({1, capacity, kv_heads, dim});
  std::vector<std::uint16_t> k_cache(static_cast<std::size_t>(cache_shape.product()));
  std::vector<std::uint16_t> v_cache(k_cache.size());
  const std::vector<float> k = random_values(k_cache.size(), 30);
  const std::vector<float> v = random_values(v_cache.size(), 31);
  for (std::size_t i = 0; i < k.size(); ++i) {
    k_cache[i] = float_to_f16_bits(k[i]);
    v_cache[i] = float_to_f16_bits(v[i]);
  }
  std::vector<float> q = random_values(heads * dim, 32);
  std::vector<std::int32_t> slot = {0};
  std::vector<std::int32_t> pos = {12};
  std::vector<std::int32_t> picks = {1, 2, 7, 12, 0};
  std::vector<std::int32_t> count = {4};
  std::vector<std::uint8_t> workspace(
      static_cast<std::size_t>(attention_decode_workspace_bytes(1, heads, dim)));
  std::vector<float> out(heads * dim);
  ASSERT_TRUE(attention_decode_f16kv(
                  backend, view(out, DType::kF32, Dims({1, heads, dim})),
                  view(q, DType::kF32, Dims({1, heads, dim})),
                  view(k_cache, DType::kF16, cache_shape), view(v_cache, DType::kF16, cache_shape),
                  view(slot, DType::kI32, Dims({1})), view(pos, DType::kI32, Dims({1})), 0.25f,
                  view(workspace, DType::kU8, Dims({static_cast<std::int64_t>(workspace.size())})),
                  view(picks, DType::kI32, Dims({1, 5})), view(count, DType::kI32, Dims({1})))
                  .is_ok());
  for (std::int64_t h = 0; h < heads; ++h) {
    std::vector<double> w;
    for (int j = 0; j < 4; ++j) {
      double dot = 0.0;
      for (std::int64_t i = 0; i < dim; ++i) {
        dot += q[static_cast<std::size_t>(h * dim + i)] *
               rounded(k[static_cast<std::size_t>(picks[static_cast<std::size_t>(j)] * dim + i)]);
      }
      w.push_back(dot * 0.25);
    }
    const double top = *std::max_element(w.begin(), w.end());
    double total = 0.0;
    for (double& x : w) {
      x = std::exp(x - top);
      total += x;
    }
    for (std::int64_t i = 0; i < dim; ++i) {
      double want = 0.0;
      for (int j = 0; j < 4; ++j) {
        want += w[static_cast<std::size_t>(j)] *
                rounded(v[static_cast<std::size_t>(picks[static_cast<std::size_t>(j)] * dim + i)]);
      }
      EXPECT_NEAR(out[static_cast<std::size_t>(h * dim + i)], want / total, 1e-5);
    }
  }
  // A selected position past the row's own is refused.
  std::vector<std::int32_t> late = {13, 0, 0, 0, 0};
  EXPECT_FALSE(attention_decode_f16kv(
                   backend, view(out, DType::kF32, Dims({1, heads, dim})),
                   view(q, DType::kF32, Dims({1, heads, dim})),
                   view(k_cache, DType::kF16, cache_shape), view(v_cache, DType::kF16, cache_shape),
                   view(slot, DType::kI32, Dims({1})), view(pos, DType::kI32, Dims({1})), 0.25f,
                   view(workspace, DType::kU8, Dims({static_cast<std::int64_t>(workspace.size())})),
                   view(late, DType::kI32, Dims({1, 5})), view(count, DType::kI32, Dims({1})))
                   .is_ok());
}

} // namespace
} // namespace cookillm
