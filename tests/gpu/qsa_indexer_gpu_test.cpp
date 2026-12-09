// The QSA indexer on the GPU against the host kernels, which
// tests/kernels/qsa_indexer_test.cpp checks against direct statements of
// llama.cpp's computation. Raw keys are copies and must be equal; pooled keys
// go through a norm and a rotation and must agree to an f16 ulp or two. The
// selection must be equal: the GPU and the host score the blocks with the same
// operations in the same order. Built only with COOKILLM_GPU_TESTS and labelled
// "gpu".

#include "core/cuda_backend.hpp"
#include "core/device_arena.hpp"
#include "core/half.hpp"
#include "core/host_backend.hpp"
#include "kernels/attention_f16kv.hpp"
#include "kernels/q4_0.hpp"
#include "kernels/qsa_indexer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

constexpr std::int64_t kDim = kQsaIndexerDim;
constexpr int kRatio = 4;

class QsaIndexerGpu : public ::testing::Test {
protected:
  template <typename T>
  TensorView device_copy(const std::vector<T> &values, DType dtype,
                         Dims shape) {
    void *data = arena_.allocate(values.size() * sizeof(T)).value();
    EXPECT_TRUE(
        gpu_.copy_to_device(data, values.data(), values.size() * sizeof(T))
            .is_ok());
    EXPECT_TRUE(gpu_.synchronize().is_ok());
    return TensorView::contiguous(data, dtype, shape, Device::kCuda).value();
  }

  // The bits of the float scores a U8 workspace holds.
  std::vector<std::uint32_t> score_bits(const TensorView &workspace) {
    const std::vector<std::uint8_t> bytes = host_copy<std::uint8_t>(workspace);
    std::vector<std::uint32_t> bits(bytes.size() / sizeof(std::uint32_t));
    std::memcpy(bits.data(), bytes.data(), bits.size() * sizeof(std::uint32_t));
    return bits;
  }

  template <typename T> std::vector<T> host_copy(const TensorView &view) {
    std::vector<T> values(static_cast<std::size_t>(view.numel()));
    EXPECT_TRUE(
        gpu_.copy_to_host(values.data(), view.data(), values.size() * sizeof(T))
            .is_ok());
    EXPECT_TRUE(gpu_.synchronize().is_ok());
    return values;
  }

  template <typename T>
  static TensorView host_view(std::vector<T> &values, DType dtype, Dims shape) {
    return TensorView::contiguous(values.data(), dtype, shape, Device::kHost)
        .value();
  }

  static std::vector<float> random_values(std::size_t count,
                                          std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> values(count);
    for (float &v : values) {
      v = normal(rng);
    }
    return values;
  }

  HostBackend cpu_;
  CudaBackend gpu_ = CudaBackend::create().value();
  DeviceArena arena_ =
      DeviceArena::create(gpu_.allocator(), std::size_t{256} << 20).value();
};

// Two slots written token by token for 37 steps, so blocks complete at
// different steps per slot.
TEST_F(QsaIndexerGpu, WritesAndPoolsKeysAsTheHostDoes) {
  const std::int64_t slots = 2, capacity = 38, rotary = 64;
  const Dims shape({slots, capacity, 2, kDim});
  std::vector<std::uint16_t> host_cache(
      static_cast<std::size_t>(shape.product()), 0);
  const TensorView device_cache = device_copy(host_cache, DType::kF16, shape);
  std::vector<float> norm = random_values(kDim, 1);
  const TensorView device_norm =
      device_copy(norm, DType::kF32, Dims({1, kDim}));
  std::vector<std::int32_t> slot_ids = {1, 0};
  const TensorView device_slots = device_copy(slot_ids, DType::kI32, Dims({2}));
  for (std::int32_t step = 0; step < 37; ++step) {
    std::vector<std::int32_t> positions = {step, std::max(0, step - 3)};
    if (step > 0 && step < 3) {
      continue; // slot 0 waits, then starts at position 0 on step 3
    }
    // The keys are 128 columns of a wider projection row.
    constexpr std::int64_t kWidth = 3 * kDim;
    std::vector<float> keys = random_values(2 * kWidth, 100 + step);
    const auto key_view = [](void *data, Device device) {
      return TensorView::strided(static_cast<float *>(data) + kDim, DType::kF32,
                                 Dims({2, kDim}), Dims({kWidth, 1}), device)
          .value();
    };
    ASSERT_TRUE(qsa_write_keys(cpu_, host_view(host_cache, DType::kF16, shape),
                               key_view(keys.data(), Device::kHost),
                               host_view(slot_ids, DType::kI32, Dims({2})),
                               host_view(positions, DType::kI32, Dims({2})),
                               host_view(norm, DType::kF32, Dims({1, kDim})),
                               1e-6f, kRatio, rotary, 1e7f)
                    .is_ok());
    ASSERT_TRUE(
        qsa_write_keys(
            gpu_, device_cache,
            key_view(device_copy(keys, DType::kF32, Dims({2, kWidth})).data(),
                     Device::kCuda),
            device_slots, device_copy(positions, DType::kI32, Dims({2})),
            device_norm, 1e-6f, kRatio, rotary, 1e7f)
            .is_ok());
  }
  const std::vector<std::uint16_t> got = host_copy<std::uint16_t>(device_cache);
  for (std::size_t row = 0; row < got.size() / kDim; ++row) {
    for (std::int64_t i = 0; i < kDim; ++i) {
      const std::size_t at = row * kDim + static_cast<std::size_t>(i);
      if (row % 2 == 0) {
        ASSERT_EQ(got[at], host_cache[at])
            << "raw row " << row / 2 << " value " << i;
      } else {
        const float want = f16_bits_to_float(host_cache[at]);
        ASSERT_NEAR(f16_bits_to_float(got[at]), want,
                    2e-3f * std::abs(want) + 1e-6f)
            << "pooled row " << row / 2 << " value " << i;
      }
    }
  }
}

// Runs of one slot in a step (slot 0's first nine positions, then slot 1's
// first six) write and pool the same cache, bit for bit, as their tokens one
// call each: a pool whose members are rows of the same call reads them from the
// call's keys.
TEST_F(QsaIndexerGpu, RunsPoolAsTheirTokensOneByOne) {
  const std::int64_t capacity = 12;
  const Dims shape({2, capacity, 2, kDim});
  const std::vector<std::uint16_t> empty(
      static_cast<std::size_t>(shape.product()), 0);
  const TensorView run_cache = device_copy(empty, DType::kF16, shape);
  const TensorView step_cache = device_copy(empty, DType::kF16, shape);
  std::vector<float> norm = random_values(kDim, 3);
  const TensorView device_norm =
      device_copy(norm, DType::kF32, Dims({1, kDim}));
  std::vector<std::int32_t> slot_ids;
  std::vector<std::int32_t> positions;
  for (std::int32_t p = 0; p < 9; ++p) {
    slot_ids.push_back(0);
    positions.push_back(p);
  }
  for (std::int32_t p = 0; p < 6; ++p) {
    slot_ids.push_back(1);
    positions.push_back(p);
  }
  const auto n = static_cast<std::int64_t>(slot_ids.size());
  const std::vector<float> keys =
      random_values(static_cast<std::size_t>(n * kDim), 4);
  const TensorView device_keys =
      device_copy(keys, DType::kF32, Dims({n, kDim}));
  ASSERT_TRUE(qsa_write_keys(gpu_, run_cache, device_keys,
                             device_copy(slot_ids, DType::kI32, Dims({n})),
                             device_copy(positions, DType::kI32, Dims({n})),
                             device_norm, 1e-6f, kRatio, 64, 1e7f)
                  .is_ok());
  for (std::int64_t t = 0; t < n; ++t) {
    const TensorView key =
        TensorView::strided(static_cast<float *>(device_keys.data()) + t * kDim,
                            DType::kF32, Dims({1, kDim}), Dims({kDim, 1}),
                            Device::kCuda)
            .value();
    ASSERT_TRUE(qsa_write_keys(gpu_, step_cache, key,
                               device_copy(
                                   std::vector<std::int32_t>{
                                       slot_ids[static_cast<std::size_t>(t)]},
                                   DType::kI32, Dims({1})),
                               device_copy(
                                   std::vector<std::int32_t>{
                                       positions[static_cast<std::size_t>(t)]},
                                   DType::kI32, Dims({1})),
                               device_norm, 1e-6f, kRatio, 64, 1e7f)
                    .is_ok());
  }
  EXPECT_EQ(host_copy<std::uint16_t>(run_cache),
            host_copy<std::uint16_t>(step_cache));
}

// A decode step's one row over more blocks than the score grid's warps cover in
// one pass.
TEST_F(QsaIndexerGpu, SelectsForOneRowOverALongContext) {
  const std::int64_t capacity = 40000, heads = 16, top_k = 2048;
  const Dims shape({1, capacity, 2, kDim});
  std::vector<std::uint16_t> cache(static_cast<std::size_t>(shape.product()));
  const std::vector<float> keys = random_values(cache.size(), 8);
  for (std::size_t i = 0; i < cache.size(); ++i) {
    cache[i] = float_to_f16_bits(keys[i]);
  }
  const std::int64_t width = qsa_selection_width(top_k, kRatio);
  std::vector<std::int32_t> slot_ids = {0};
  for (const std::int32_t position : {2051, 21000, 39998}) {
    SCOPED_TRACE("position " + std::to_string(position));
    std::vector<std::int32_t> positions = {position};
    std::vector<float> q = random_values(heads * kDim, 60 + position);
    std::vector<std::int32_t> want(static_cast<std::size_t>(width), -1);
    std::vector<std::int32_t> want_counts(1);
    std::vector<std::uint8_t> host_workspace(static_cast<std::size_t>(
        qsa_select_workspace_bytes(1, capacity, kRatio)));
    ASSERT_TRUE(
        qsa_select(
            cpu_, host_view(want, DType::kI32, Dims({1, width})),
            host_view(want_counts, DType::kI32, Dims({1})),
            host_view(q, DType::kF32, Dims({1, heads, kDim})),
            host_view(cache, DType::kF16, shape),
            host_view(slot_ids, DType::kI32, Dims({1})),
            host_view(positions, DType::kI32, Dims({1})), kRatio, top_k,
            1.0f / std::sqrt(128.0f),
            host_view(host_workspace, DType::kU8,
                      Dims({static_cast<std::int64_t>(host_workspace.size())})))
            .is_ok());
    const TensorView selected = device_copy(
        std::vector<std::int32_t>(static_cast<std::size_t>(width), -1),
        DType::kI32, Dims({1, width}));
    const TensorView counts =
        device_copy(std::vector<std::int32_t>(1), DType::kI32, Dims({1}));
    const TensorView workspace = device_copy(
        std::vector<std::uint8_t>(host_workspace.size(), 0xff), DType::kU8,
        Dims({static_cast<std::int64_t>(host_workspace.size())}));
    ASSERT_TRUE(qsa_select(gpu_, selected, counts,
                           device_copy(q, DType::kF32, Dims({1, heads, kDim})),
                           device_copy(cache, DType::kF16, shape),
                           device_copy(slot_ids, DType::kI32, Dims({1})),
                           device_copy(positions, DType::kI32, Dims({1})),
                           kRatio, top_k, 1.0f / std::sqrt(128.0f), workspace)
                    .is_ok());
    ASSERT_EQ(host_copy<std::int32_t>(counts), want_counts);
    const std::vector<std::int32_t> got = host_copy<std::int32_t>(selected);
    EXPECT_TRUE(
        std::equal(got.begin(), got.begin() + want_counts[0], want.begin()));
  }
}

// Random pooled keys with groups of equal keys, so the cut falls among equal
// scores, at positions that read every position, just past the budget, and far
// past it.
TEST_F(QsaIndexerGpu, SelectsTheSameBlocksAsTheHost) {
  const std::int64_t slots = 2, capacity = 8192, heads = 4, top_k = 2048;
  const Dims shape({slots, capacity, 2, kDim});
  std::vector<std::uint16_t> cache(static_cast<std::size_t>(shape.product()));
  const std::vector<float> keys = random_values(cache.size(), 7);
  for (std::size_t i = 0; i < cache.size(); ++i) {
    cache[i] = float_to_f16_bits(keys[i]);
  }
  // Every fourth block of slot 1 shares the pooled key of its predecessor.
  for (std::int64_t b = 1; b < capacity / kRatio; b += 4) {
    const std::int64_t from =
        ((capacity + (b - 1) * kRatio + kRatio - 1) * 2 + 1) * kDim;
    const std::int64_t to =
        ((capacity + b * kRatio + kRatio - 1) * 2 + 1) * kDim;
    std::copy_n(cache.begin() + from, kDim, cache.begin() + to);
  }
  const TensorView device_cache = device_copy(cache, DType::kF16, shape);
  const std::int64_t width = qsa_selection_width(top_k, kRatio);
  for (const auto &[p0, p1] : {std::pair{2050, 2050}, std::pair{2051, 2052},
                               std::pair{4099, 8191}, std::pair{6000, 5003}}) {
    SCOPED_TRACE("positions " + std::to_string(p0) + ", " + std::to_string(p1));
    std::vector<std::int32_t> slot_ids = {0, 1};
    std::vector<std::int32_t> positions = {p0, p1};
    std::vector<float> q = random_values(2 * heads * kDim, 50 + p0);
    std::vector<std::int32_t> want(static_cast<std::size_t>(2 * width), -1);
    std::vector<std::int32_t> want_counts(2);
    std::vector<std::uint8_t> host_workspace(static_cast<std::size_t>(
        qsa_select_workspace_bytes(2, capacity, kRatio)));
    ASSERT_TRUE(
        qsa_select(
            cpu_, host_view(want, DType::kI32, Dims({2, width})),
            host_view(want_counts, DType::kI32, Dims({2})),
            host_view(q, DType::kF32, Dims({2, heads, kDim})),
            host_view(cache, DType::kF16, shape),
            host_view(slot_ids, DType::kI32, Dims({2})),
            host_view(positions, DType::kI32, Dims({2})), kRatio, top_k,
            1.0f / std::sqrt(128.0f),
            host_view(host_workspace, DType::kU8,
                      Dims({static_cast<std::int64_t>(host_workspace.size())})))
            .is_ok());
    std::vector<std::int32_t> none(static_cast<std::size_t>(2 * width), -1);
    const TensorView selected =
        device_copy(none, DType::kI32, Dims({2, width}));
    const TensorView counts =
        device_copy(std::vector<std::int32_t>(2), DType::kI32, Dims({2}));
    // All bits set: a score the device does not write reads as NaN.
    const TensorView workspace = device_copy(
        std::vector<std::uint8_t>(host_workspace.size(), 0xff), DType::kU8,
        Dims({static_cast<std::int64_t>(host_workspace.size())}));
    ASSERT_TRUE(qsa_select(gpu_, selected, counts,
                           device_copy(q, DType::kF32, Dims({2, heads, kDim})),
                           device_cache,
                           device_copy(slot_ids, DType::kI32, Dims({2})),
                           device_copy(positions, DType::kI32, Dims({2})),
                           kRatio, top_k, 1.0f / std::sqrt(128.0f), workspace)
                    .is_ok());
    const std::vector<std::int32_t> got_counts =
        host_copy<std::int32_t>(counts);
    ASSERT_EQ(got_counts, want_counts);
    const std::vector<std::int32_t> got = host_copy<std::int32_t>(selected);
    for (std::int64_t t = 0; t < 2; ++t) {
      const auto begin = static_cast<std::size_t>(t * width);
      const auto end = begin + static_cast<std::size_t>(
                                   want_counts[static_cast<std::size_t>(t)]);
      EXPECT_TRUE(std::equal(got.begin() + begin, got.begin() + end,
                             want.begin() + begin))
          << "row " << t;
    }
  }
}

// The pick split across many chunks of a row: pooled keys repeat with a period
// of 37 blocks, so each score is shared by hundreds of blocks in every chunk
// and the cut falls among ties spread over the whole row; one row's query is
// zero, so every score is 0 and the lowest blocks win; one row has exactly the
// budget's blocks and reads every position. 72 rows of 32 chunks make the CUDA
// blocks take two chunks each, the split used for prompt steps.
TEST_F(QsaIndexerGpu, PicksAcrossChunksAmongTiesAsTheHost) {
  const std::int64_t capacity = 131072, heads = 4, top_k = 2048, n = 72;
  const Dims shape({1, capacity, 2, kDim});
  std::vector<std::uint16_t> cache(static_cast<std::size_t>(shape.product()));
  const std::vector<float> keys = random_values(37 * 2 * kDim, 11);
  for (std::int64_t p = 0; p < capacity; ++p) {
    const std::int64_t source = (p / kRatio) % 37;
    for (std::int64_t i = 0; i < 2 * kDim; ++i) {
      cache[static_cast<std::size_t>(p * 2 * kDim + i)] = float_to_f16_bits(
          keys[static_cast<std::size_t>(source * 2 * kDim + i)]);
    }
  }
  const std::int64_t width = qsa_selection_width(top_k, kRatio);
  std::vector<std::int32_t> slot_ids(n, 0);
  std::vector<std::int32_t> positions = {131071, 70001, 2050, 99998};
  for (std::int64_t t = 4; t < n; ++t) {
    positions.push_back(static_cast<std::int32_t>(2047 + (t * 18119) % 129000));
  }
  std::vector<float> q = random_values(n * heads * kDim, 12);
  std::fill(q.begin() + 3 * heads * kDim, q.end(), 0.0f);
  std::vector<std::int32_t> want(static_cast<std::size_t>(n * width), -1);
  std::vector<std::int32_t> want_counts(n);
  std::vector<std::uint8_t> host_workspace(static_cast<std::size_t>(
      qsa_select_workspace_bytes(n, capacity, kRatio)));
  ASSERT_TRUE(
      qsa_select(
          cpu_, host_view(want, DType::kI32, Dims({n, width})),
          host_view(want_counts, DType::kI32, Dims({n})),
          host_view(q, DType::kF32, Dims({n, heads, kDim})),
          host_view(cache, DType::kF16, shape),
          host_view(slot_ids, DType::kI32, Dims({n})),
          host_view(positions, DType::kI32, Dims({n})), kRatio, top_k,
          1.0f / std::sqrt(128.0f),
          host_view(host_workspace, DType::kU8,
                    Dims({static_cast<std::int64_t>(host_workspace.size())})))
          .is_ok());
  const TensorView selected =
      device_copy(std::vector<std::int32_t>(want.size(), -1), DType::kI32,
                  Dims({n, width}));
  const TensorView counts =
      device_copy(std::vector<std::int32_t>(n), DType::kI32, Dims({n}));
  const TensorView workspace = device_copy(
      std::vector<std::uint8_t>(host_workspace.size(), 0xff), DType::kU8,
      Dims({static_cast<std::int64_t>(host_workspace.size())}));
  ASSERT_TRUE(qsa_select(gpu_, selected, counts,
                         device_copy(q, DType::kF32, Dims({n, heads, kDim})),
                         device_copy(cache, DType::kF16, shape),
                         device_copy(slot_ids, DType::kI32, Dims({n})),
                         device_copy(positions, DType::kI32, Dims({n})), kRatio,
                         top_k, 1.0f / std::sqrt(128.0f), workspace)
                  .is_ok());
  ASSERT_EQ(host_copy<std::int32_t>(counts), want_counts);
  const std::vector<std::int32_t> got = host_copy<std::int32_t>(selected);
  for (std::int64_t t = 0; t < n; ++t) {
    const auto begin = static_cast<std::size_t>(t * width);
    const auto end = begin + static_cast<std::size_t>(
                                 want_counts[static_cast<std::size_t>(t)]);
    EXPECT_TRUE(std::equal(got.begin() + begin, got.begin() + end,
                           want.begin() + begin))
        << "row " << t;
  }
  // The zero query takes the budget's lowest blocks.
  EXPECT_EQ(got[static_cast<std::size_t>(3 * width + (top_k - 1))], top_k - 1);
}

TEST_F(QsaIndexerGpu, AttentionOverASelectionMatchesTheHost) {
  const std::int64_t capacity = 3000, heads = 16, kv_heads = 2, dim = 256;
  const Dims shape({1, capacity, kv_heads, dim});
  std::vector<std::uint16_t> k_cache(static_cast<std::size_t>(shape.product()));
  std::vector<std::uint16_t> v_cache(k_cache.size());
  const std::vector<float> k = random_values(k_cache.size(), 60);
  const std::vector<float> v = random_values(v_cache.size(), 61);
  for (std::size_t i = 0; i < k.size(); ++i) {
    k_cache[i] = float_to_f16_bits(k[i] * 2.0f);
    v_cache[i] = float_to_f16_bits(v[i]);
  }
  std::vector<float> q = random_values(heads * dim, 62);
  std::vector<std::int32_t> slot = {0};
  std::vector<std::int32_t> pos = {2999};
  std::vector<std::int32_t> picks;
  for (std::int32_t p = 0; p < 3000 && picks.size() < 2051; p += 1 + p % 3) {
    picks.push_back(p);
  }
  std::vector<std::int32_t> count = {static_cast<std::int32_t>(picks.size())};
  const auto width = static_cast<std::int64_t>(picks.size());
  std::vector<std::uint8_t> workspace(static_cast<std::size_t>(
      attention_decode_workspace_bytes(1, heads, dim)));
  std::vector<float> want(static_cast<std::size_t>(heads * dim));
  ASSERT_TRUE(
      attention_decode_f16kv(
          cpu_, host_view(want, DType::kF32, Dims({1, heads, dim})),
          host_view(q, DType::kF32, Dims({1, heads, dim})),
          host_view(k_cache, DType::kF16, shape),
          host_view(v_cache, DType::kF16, shape),
          host_view(slot, DType::kI32, Dims({1})),
          host_view(pos, DType::kI32, Dims({1})), 1.0f / 16.0f,
          host_view(workspace, DType::kU8,
                    Dims({static_cast<std::int64_t>(workspace.size())})),
          host_view(picks, DType::kI32, Dims({1, width})),
          host_view(count, DType::kI32, Dims({1})))
          .is_ok());
  const TensorView out = device_copy(std::vector<float>(want.size()),
                                     DType::kF32, Dims({1, heads, dim}));
  ASSERT_TRUE(
      attention_decode_f16kv(
          gpu_, out, device_copy(q, DType::kF32, Dims({1, heads, dim})),
          device_copy(k_cache, DType::kF16, shape),
          device_copy(v_cache, DType::kF16, shape),
          device_copy(slot, DType::kI32, Dims({1})),
          device_copy(pos, DType::kI32, Dims({1})), 1.0f / 16.0f,
          device_copy(workspace, DType::kU8,
                      Dims({static_cast<std::int64_t>(workspace.size())})),
          device_copy(picks, DType::kI32, Dims({1, width})),
          device_copy(count, DType::kI32, Dims({1})))
          .is_ok());
  const std::vector<float> got = host_copy<float>(out);
  float scale = 0.0f;
  for (const float w : want) {
    scale = std::max(scale, std::abs(w));
  }
  for (std::size_t i = 0; i < want.size(); ++i) {
    ASSERT_NEAR(got[i], want[i], 64.0f * 1.2e-7f * scale) << "at " << i;
  }
}

// A step of many rows scores a run's keys once per group of rows, for a run and
// for rows of another slot ahead of it in the same group. With 16 heads each
// score must be bit for bit the one a row alone gets. With 4 heads the tile
// kernel sums in llama.cpp's order instead, so each score must be within the
// rounding of its products: 2 * 128 float roundings of the sum of their
// magnitudes. The selections must match the host's either way.
TEST_F(QsaIndexerGpu, ScoresManyRowsAsEachRowAlone) {
  const std::int64_t slots = 2, capacity = 8192, top_k = 2048;
  const Dims shape({slots, capacity, 2, kDim});
  std::vector<std::uint16_t> cache(static_cast<std::size_t>(shape.product()));
  const std::vector<float> keys = random_values(cache.size(), 11);
  for (std::size_t i = 0; i < cache.size(); ++i) {
    cache[i] = float_to_f16_bits(keys[i]);
  }
  const TensorView device_cache = device_copy(cache, DType::kF16, shape);
  const std::int64_t width = qsa_selection_width(top_k, kRatio);
  const std::int64_t blocks = capacity / kRatio;
  // Three rows of slot 0, then a run of slot 1 that crosses groups of 64 rows.
  std::vector<std::int32_t> slot_ids = {0, 0, 0};
  std::vector<std::int32_t> positions = {2050, 4000, 8191};
  for (std::int32_t p = 6000; p < 6130; ++p) {
    slot_ids.push_back(1);
    positions.push_back(p);
  }
  const auto n = static_cast<std::int64_t>(slot_ids.size());
  for (const std::int64_t heads : {4, 16}) {
    SCOPED_TRACE(std::to_string(heads) + " heads");
    std::vector<float> q =
        random_values(static_cast<std::size_t>(n * heads * kDim), 70 + heads);
    const float weight = 1.0f / std::sqrt(128.0f);
    const auto workspace_bytes = static_cast<std::size_t>(
        qsa_select_workspace_bytes(n, capacity, kRatio));
    const TensorView selected = device_copy(
        std::vector<std::int32_t>(static_cast<std::size_t>(n * width), -1),
        DType::kI32, Dims({n, width}));
    const TensorView counts =
        device_copy(std::vector<std::int32_t>(static_cast<std::size_t>(n)),
                    DType::kI32, Dims({n}));
    const TensorView workspace = device_copy(
        std::vector<std::uint8_t>(workspace_bytes, 0xff), DType::kU8,
        Dims({static_cast<std::int64_t>(workspace_bytes)}));
    ASSERT_TRUE(qsa_select(gpu_, selected, counts,
                           device_copy(q, DType::kF32, Dims({n, heads, kDim})),
                           device_cache,
                           device_copy(slot_ids, DType::kI32, Dims({n})),
                           device_copy(positions, DType::kI32, Dims({n})),
                           kRatio, top_k, weight, workspace)
                    .is_ok());
    const std::vector<std::uint32_t> scores = score_bits(workspace);

    std::vector<std::int32_t> want(static_cast<std::size_t>(n * width), -1);
    std::vector<std::int32_t> want_counts(static_cast<std::size_t>(n));
    std::vector<std::uint8_t> host_workspace(workspace_bytes);
    ASSERT_TRUE(
        qsa_select(
            cpu_, host_view(want, DType::kI32, Dims({n, width})),
            host_view(want_counts, DType::kI32, Dims({n})),
            host_view(q, DType::kF32, Dims({n, heads, kDim})),
            host_view(cache, DType::kF16, shape),
            host_view(slot_ids, DType::kI32, Dims({n})),
            host_view(positions, DType::kI32, Dims({n})), kRatio, top_k, weight,
            host_view(host_workspace, DType::kU8,
                      Dims({static_cast<std::int64_t>(host_workspace.size())})))
            .is_ok());
    ASSERT_EQ(host_copy<std::int32_t>(counts), want_counts);
    const std::vector<std::int32_t> got = host_copy<std::int32_t>(selected);

    for (std::int64_t t = 0; t < n; ++t) {
      SCOPED_TRACE("row " + std::to_string(t));
      const auto begin = static_cast<std::size_t>(t * width);
      const auto end = begin + static_cast<std::size_t>(
                                   want_counts[static_cast<std::size_t>(t)]);
      EXPECT_TRUE(std::equal(got.begin() + begin, got.begin() + end,
                             want.begin() + begin));
      // The row alone, through the one-row kernel.
      const auto row_q = std::vector<float>(q.begin() + t * heads * kDim,
                                            q.begin() + (t + 1) * heads * kDim);
      const auto one_bytes = static_cast<std::size_t>(
          qsa_select_workspace_bytes(1, capacity, kRatio));
      const TensorView one =
          device_copy(std::vector<std::uint8_t>(one_bytes, 0xff), DType::kU8,
                      Dims({static_cast<std::int64_t>(one_bytes)}));
      ASSERT_TRUE(
          qsa_select(
              gpu_,
              device_copy(std::vector<std::int32_t>(width), DType::kI32,
                          Dims({1, width})),
              device_copy(std::vector<std::int32_t>(1), DType::kI32, Dims({1})),
              device_copy(row_q, DType::kF32, Dims({1, heads, kDim})),
              device_cache,
              device_copy(std::vector<std::int32_t>{slot_ids[t]}, DType::kI32,
                          Dims({1})),
              device_copy(std::vector<std::int32_t>{positions[t]}, DType::kI32,
                          Dims({1})),
              kRatio, top_k, weight, one)
              .is_ok());
      const std::vector<std::uint32_t> alone = score_bits(one);
      const std::int64_t row_blocks =
          (positions[static_cast<std::size_t>(t)] + 1) / kRatio;
      for (std::int64_t b = 0; b < row_blocks; ++b) {
        const std::uint32_t got_bits =
            scores[static_cast<std::size_t>(t * blocks + b)];
        const std::uint32_t alone_bits = alone[static_cast<std::size_t>(b)];
        // Equal bits also cover rows within the budget, which are not scored
        // (the fill stays).
        if (heads != 4 || got_bits == alone_bits) {
          ASSERT_EQ(got_bits, alone_bits) << "block " << b;
          continue;
        }
        // The pooled key of block b of the row's slot, part 1 of its last
        // position.
        const std::size_t key = static_cast<std::size_t>(
            ((slot_ids[static_cast<std::size_t>(t)] * capacity + b * kRatio +
              kRatio - 1) *
                 2 +
             1) *
            kDim);
        double magnitude = 0.0;
        for (std::int64_t i = 0; i < heads * kDim; ++i) {
          magnitude +=
              std::abs(row_q[static_cast<std::size_t>(i)] *
                       f16_bits_to_float(
                           cache[key + static_cast<std::size_t>(i % kDim)]));
        }
        float got_score = 0.0f;
        float alone_score = 0.0f;
        std::memcpy(&got_score, &got_bits, sizeof(float));
        std::memcpy(&alone_score, &alone_bits, sizeof(float));
        ASSERT_NEAR(got_score, alone_score,
                    2.0 * kDim * 1.2e-7 * weight * magnitude)
            << "block " << b;
      }
    }
  }
}

// The q4_0 indexer cache: raw keys are the host's bytes; pooled keys go through
// a norm and a rotation that may round differently by an ulp, so each value is
// within one step of its block
// (|d|) of the host's. Selection over random q4_0 keys is the host's, by the
// one-row kernel and the many-row kernel alike.
TEST_F(QsaIndexerGpu, Q4CacheWritesAndSelectsAsTheHost) {
  constexpr std::int64_t kKeyBytes = q4_0_bytes(kDim);
  {
    const std::int64_t slots = 2, capacity = 38, rotary = 64;
    const Dims shape({slots, capacity, 2, kKeyBytes});
    std::vector<std::uint8_t> host_cache(
        static_cast<std::size_t>(shape.product()), 0);
    const TensorView device_cache = device_copy(host_cache, DType::kU8, shape);
    std::vector<float> norm = random_values(kDim, 1);
    const TensorView device_norm =
        device_copy(norm, DType::kF32, Dims({1, kDim}));
    std::vector<std::int32_t> slot_ids = {1, 0};
    for (std::int32_t step = 0; step < 37; ++step) {
      std::vector<std::int32_t> positions = {step, std::max(0, step - 3)};
      if (step > 0 && step < 3) {
        continue;
      }
      std::vector<float> keys = random_values(2 * kDim, 100 + step);
      ASSERT_TRUE(qsa_write_keys(cpu_, host_view(host_cache, DType::kU8, shape),
                                 host_view(keys, DType::kF32, Dims({2, kDim})),
                                 host_view(slot_ids, DType::kI32, Dims({2})),
                                 host_view(positions, DType::kI32, Dims({2})),
                                 host_view(norm, DType::kF32, Dims({1, kDim})),
                                 1e-6f, kRatio, rotary, 1e7f)
                      .is_ok());
      ASSERT_TRUE(
          qsa_write_keys(gpu_, device_cache,
                         device_copy(keys, DType::kF32, Dims({2, kDim})),
                         device_copy(slot_ids, DType::kI32, Dims({2})),
                         device_copy(positions, DType::kI32, Dims({2})),
                         device_norm, 1e-6f, kRatio, rotary, 1e7f)
              .is_ok());
    }
    const std::vector<std::uint8_t> got = host_copy<std::uint8_t>(device_cache);
    const auto value = [](const std::uint8_t *key, std::int64_t i, float *d) {
      const std::uint8_t *block = key + i / 32 * kQ4_0BlockBytes;
      std::uint16_t bits = 0;
      std::memcpy(&bits, block, 2);
      *d = f16_bits_to_float(bits);
      const int q = (block[2 + i % 16] >> (4 * ((i % 32) / 16))) & 0xF;
      return static_cast<float>(q - 8) * *d;
    };
    for (std::size_t key = 0; key < got.size() / kKeyBytes; ++key) {
      const std::uint8_t *g = got.data() + key * kKeyBytes;
      const std::uint8_t *w = host_cache.data() + key * kKeyBytes;
      if (key % 2 == 0) {
        ASSERT_TRUE(std::equal(g, g + kKeyBytes, w)) << "raw key " << key / 2;
        continue;
      }
      for (std::int64_t i = 0; i < kDim; ++i) {
        float dg = 0.0f;
        float dw = 0.0f;
        const float vg = value(g, i, &dg);
        const float vw = value(w, i, &dw);
        ASSERT_NEAR(vg, vw, 1.01f * std::abs(dw) + 1e-6f)
            << "pooled key " << key / 2 << " value " << i;
      }
    }
  }
  const std::int64_t slots = 2, capacity = 8192, top_k = 2048;
  const Dims shape({slots, capacity, 2, kKeyBytes});
  std::vector<std::uint8_t> cache(static_cast<std::size_t>(shape.product()));
  std::mt19937 rng(23);
  std::uniform_int_distribution<int> byte(0, 255);
  std::normal_distribution<float> scale(0.0f, 0.2f);
  for (std::size_t at = 0; at < cache.size(); at += kQ4_0BlockBytes) {
    const std::uint16_t d = float_to_f16_bits(scale(rng));
    std::memcpy(cache.data() + at, &d, 2);
    for (int j = 0; j < 16; ++j) {
      cache[at + 2 + static_cast<std::size_t>(j)] =
          static_cast<std::uint8_t>(byte(rng));
    }
  }
  const TensorView device_cache = device_copy(cache, DType::kU8, shape);
  const std::int64_t width = qsa_selection_width(top_k, kRatio);
  std::vector<std::int32_t> slot_ids = {0, 0, 0};
  std::vector<std::int32_t> positions = {2050, 4000, 8191};
  for (std::int32_t p = 6000; p < 6020; ++p) {
    slot_ids.push_back(1);
    positions.push_back(p);
  }
  const std::int64_t heads = 16;
  const float weight = 1.0f / std::sqrt(128.0f);
  for (const std::int64_t n :
       {std::int64_t{1}, static_cast<std::int64_t>(slot_ids.size())}) {
    SCOPED_TRACE(std::to_string(n) + " rows");
    std::vector<std::int32_t> row_slots(slot_ids.begin(), slot_ids.begin() + n);
    std::vector<std::int32_t> row_positions(positions.begin(),
                                            positions.begin() + n);
    std::vector<float> q =
        random_values(static_cast<std::size_t>(n * heads * kDim), 90);
    const auto workspace_bytes = static_cast<std::size_t>(
        qsa_select_workspace_bytes(n, capacity, kRatio));
    std::vector<std::int32_t> want(static_cast<std::size_t>(n * width), -1);
    std::vector<std::int32_t> want_counts(static_cast<std::size_t>(n));
    std::vector<std::uint8_t> host_workspace(workspace_bytes);
    ASSERT_TRUE(
        qsa_select(
            cpu_, host_view(want, DType::kI32, Dims({n, width})),
            host_view(want_counts, DType::kI32, Dims({n})),
            host_view(q, DType::kF32, Dims({n, heads, kDim})),
            host_view(cache, DType::kU8, shape),
            host_view(row_slots, DType::kI32, Dims({n})),
            host_view(row_positions, DType::kI32, Dims({n})), kRatio, top_k,
            weight,
            host_view(host_workspace, DType::kU8,
                      Dims({static_cast<std::int64_t>(workspace_bytes)})))
            .is_ok());
    const TensorView selected = device_copy(
        std::vector<std::int32_t>(static_cast<std::size_t>(n * width), -1),
        DType::kI32, Dims({n, width}));
    const TensorView counts =
        device_copy(std::vector<std::int32_t>(static_cast<std::size_t>(n)),
                    DType::kI32, Dims({n}));
    const TensorView workspace = device_copy(
        std::vector<std::uint8_t>(workspace_bytes, 0xff), DType::kU8,
        Dims({static_cast<std::int64_t>(workspace_bytes)}));
    ASSERT_TRUE(qsa_select(gpu_, selected, counts,
                           device_copy(q, DType::kF32, Dims({n, heads, kDim})),
                           device_cache,
                           device_copy(row_slots, DType::kI32, Dims({n})),
                           device_copy(row_positions, DType::kI32, Dims({n})),
                           kRatio, top_k, weight, workspace)
                    .is_ok());
    ASSERT_EQ(host_copy<std::int32_t>(counts), want_counts);
    const std::vector<std::int32_t> got = host_copy<std::int32_t>(selected);
    for (std::int64_t t = 0; t < n; ++t) {
      const auto begin = static_cast<std::size_t>(t * width);
      const auto end = begin + static_cast<std::size_t>(
                                   want_counts[static_cast<std::size_t>(t)]);
      EXPECT_TRUE(std::equal(got.begin() + begin, got.begin() + end,
                             want.begin() + begin))
          << "row " << t;
    }
  }
}

} // namespace
} // namespace cookillm
