// attention_prefill_f16kv on the GPU against attention in float64 over the same float16 cache,
// every value within the bound its roundings allow (support/sparse_attention_ref.hpp), and beside
// llama.cpp's flash attention (attention_prefill_ggml) on the same inputs: no further from the
// float64 result. The selections are made the way qsa_select makes them, every position while the
// context holds at most top_k / ratio blocks, then the top_k / ratio best blocks and the newest
// positions, with neighbouring tokens choosing mostly the same blocks. Built only with
// COOKILLM_GPU_TESTS and labelled "gpu".

#include "core/cuda_backend.hpp"
#include "core/device_arena.hpp"
#include "core/half.hpp"
#include "kernels/attention_prefill_f16kv.hpp"
#include "kernels/attention_prefill_ggml.hpp"
#include "kernels/q4_0.hpp"
#include "support/sparse_attention_ref.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

constexpr std::int64_t kHeads = 16;
constexpr std::int64_t kKvHeads = 2;
constexpr std::int64_t kDim = 256;
constexpr std::int64_t kTopK = 2048;
constexpr int kRatio = 4;
constexpr std::int64_t kWidth = kTopK + kRatio - 1;
constexpr std::int64_t kSlots = 2;
constexpr std::int32_t kSlot = 1;
constexpr float kScale = 0.0625f; // 1 / sqrt(kDim)

struct Case {
  std::int64_t start = 0;
  std::int64_t n = 0;
  std::int64_t capacity = 0;
  std::int64_t check_every = 1; // the tokens whose rows are checked in float64
};

std::string describe(const Case& c) {
  return std::to_string(c.n) + " tokens from position " + std::to_string(c.start) + " in " +
         std::to_string(c.capacity) + " cells";
}

// The cells a token at `position` reads: every position while there are at most kTopK / kRatio
// complete blocks, otherwise the kTopK / kRatio blocks of highest `merit` plus a token's own
// noise, in order, then the newest positions. Ties fall to the lower block.
std::vector<std::int32_t> select(std::int64_t position, const std::vector<double>& merit,
                                 std::mt19937& random) {
  const std::int64_t blocks = (position + 1) / kRatio;
  std::vector<std::int32_t> cells;
  if (blocks <= kTopK / kRatio) {
    cells.resize(static_cast<std::size_t>(position + 1));
    std::iota(cells.begin(), cells.end(), 0);
    return cells;
  }
  std::normal_distribution<double> noise(0.0, 0.3);
  std::vector<std::pair<double, std::int32_t>> ranked;
  for (std::int32_t b = 0; b < blocks; ++b) {
    ranked.emplace_back(-(merit[static_cast<std::size_t>(b)] + noise(random)), b);
  }
  std::partial_sort(ranked.begin(), ranked.begin() + kTopK / kRatio, ranked.end());
  std::vector<std::int32_t> chosen;
  for (std::int64_t i = 0; i < kTopK / kRatio; ++i) {
    chosen.push_back(ranked[static_cast<std::size_t>(i)].second);
  }
  std::sort(chosen.begin(), chosen.end());
  for (std::int32_t b : chosen) {
    for (int j = 0; j < kRatio; ++j) {
      cells.push_back(b * kRatio + j);
    }
  }
  for (std::int64_t p = blocks * kRatio; p <= position; ++p) {
    cells.push_back(static_cast<std::int32_t>(p));
  }
  return cells;
}

class AttentionPrefillGpuTest : public ::testing::Test {
protected:
  void SetUp() override {
    if (!attention_prefill_supported(cuda_, kHeads, kKvHeads, kDim)) {
      GTEST_SKIP() << "the kernel does not run on this device";
    }
  }

  template <typename T>
  TensorView upload(const std::vector<T>& values, DType dtype, const Dims& shape) {
    void* device = arena_.allocate(values.size() * sizeof(T)).value();
    EXPECT_TRUE(cuda_.copy_to_device(device, values.data(), values.size() * sizeof(T)).is_ok());
    return TensorView::contiguous(device, dtype, shape, Device::kCuda).value();
  }

  TensorView zeros(DType dtype, const Dims& shape, std::int64_t bytes) {
    void* device = arena_.allocate(static_cast<std::size_t>(bytes)).value();
    EXPECT_TRUE(cuda_.fill_zero(device, static_cast<std::size_t>(bytes)).is_ok());
    return TensorView::contiguous(device, dtype, shape, Device::kCuda).value();
  }

  std::vector<float> download(const TensorView& view) {
    std::vector<float> values(static_cast<std::size_t>(view.numel()));
    EXPECT_TRUE(
        cuda_.copy_to_host(values.data(), view.data(), values.size() * sizeof(float)).is_ok());
    EXPECT_TRUE(cuda_.synchronize().is_ok());
    return values;
  }

  // The case's inputs: the sequence in slot kSlot, written up to its last position and zero after
  // it, the other slot all NaN, so a read of the wrong slot shows.
  struct Host {
    std::vector<float> q;
    std::vector<std::uint16_t> k, v; // slot kSlot only
    std::vector<std::vector<std::int32_t>> cells;
  };

  Host make(const Case& c) {
    std::mt19937 random(static_cast<std::uint32_t>(c.start * 7919 + c.n));
    std::normal_distribution<float> normal(0.0f, 1.0f);
    Host host;
    host.q.resize(static_cast<std::size_t>(c.n * kHeads * kDim));
    for (float& x : host.q) {
      x = 2.0f * normal(random);
    }
    const std::size_t slot_size = static_cast<std::size_t>(c.capacity * kKvHeads * kDim);
    host.k.assign(slot_size, 0);
    host.v.assign(slot_size, 0);
    const std::size_t written = static_cast<std::size_t>((c.start + c.n) * kKvHeads * kDim);
    for (std::size_t i = 0; i < written; ++i) {
      host.k[i] = float_to_f16_bits(normal(random));
      host.v[i] = float_to_f16_bits(normal(random));
    }
    std::vector<double> merit(static_cast<std::size_t>((c.start + c.n) / kRatio + 1));
    for (double& m : merit) {
      m = normal(random);
    }
    for (std::int64_t t = 0; t < c.n; ++t) {
      host.cells.push_back(select(c.start + t, merit, random));
    }
    return host;
  }

  struct OnDevice {
    TensorView q, k, v, k_slot, v_slot, slots, selected, counts, out, out_ggml;
  };

  OnDevice upload_case(const Case& c, const Host& host) {
    OnDevice dev;
    dev.q = upload(host.q, DType::kF32, Dims({c.n, kHeads, kDim}));
    const std::size_t slot_size = host.k.size();
    std::vector<std::uint16_t> k(slot_size * kSlots, 0x7e00); // NaN
    std::vector<std::uint16_t> v(slot_size * kSlots, 0x7e00);
    std::copy(host.k.begin(), host.k.end(), k.begin() + kSlot * slot_size);
    std::copy(host.v.begin(), host.v.end(), v.begin() + kSlot * slot_size);
    const Dims cache({kSlots, c.capacity, kKvHeads, kDim});
    dev.k = upload(k, DType::kF16, cache);
    dev.v = upload(v, DType::kF16, cache);
    const Dims slot({c.capacity, kKvHeads, kDim});
    const std::size_t slot_bytes = slot_size * sizeof(std::uint16_t);
    dev.k_slot = TensorView::contiguous(static_cast<char*>(dev.k.data()) + kSlot * slot_bytes,
                                        DType::kF16, slot, Device::kCuda)
                     .value();
    dev.v_slot = TensorView::contiguous(static_cast<char*>(dev.v.data()) + kSlot * slot_bytes,
                                        DType::kF16, slot, Device::kCuda)
                     .value();
    dev.slots = upload(std::vector<std::int32_t>(static_cast<std::size_t>(c.n), kSlot), DType::kI32,
                       Dims({c.n}));
    std::vector<std::int32_t> selected(static_cast<std::size_t>(c.n * kWidth), -7);
    std::vector<std::int32_t> counts;
    for (std::int64_t t = 0; t < c.n; ++t) {
      const auto& cells = host.cells[static_cast<std::size_t>(t)];
      std::copy(cells.begin(), cells.end(), selected.begin() + t * kWidth);
      counts.push_back(static_cast<std::int32_t>(cells.size()));
    }
    dev.selected = upload(selected, DType::kI32, Dims({c.n, kWidth}));
    dev.counts = upload(counts, DType::kI32, Dims({c.n}));
    const std::int64_t out_bytes = c.n * kHeads * kDim * static_cast<std::int64_t>(sizeof(float));
    dev.out = zeros(DType::kF32, Dims({c.n, kHeads, kDim}), out_bytes);
    dev.out_ggml = zeros(DType::kF32, Dims({c.n, kHeads, kDim}), out_bytes);
    return dev;
  }

  Status run(const Case& c, const OnDevice& dev, const TensorView& slots) {
    const std::int64_t bytes = attention_prefill_workspace_bytes(cuda_, c.n, kWidth, c.capacity);
    const TensorView workspace = zeros(DType::kU8, Dims({bytes}), bytes);
    return attention_prefill_f16kv(cuda_, dev.out, dev.q, dev.k, dev.v, slots, dev.selected,
                                   dev.counts, kScale, workspace);
  }

  Status run_ggml(const Case& c, const OnDevice& dev) {
    const std::int64_t end = c.start + c.n;
    const std::int64_t cells = attention_prefill_ggml_cells(end, c.capacity);
    const std::int64_t selection_max = attention_prefill_ggml_selection_max(end, kTopK, kRatio);
    const std::int64_t bytes = attention_prefill_ggml_workspace_bytes(cuda_, c.n, kHeads, kKvHeads,
                                                                      kDim, cells, selection_max);
    const TensorView workspace = zeros(DType::kU8, Dims({bytes}), bytes);
    return attention_prefill_ggml(cuda_, dev.out_ggml, dev.q, dev.k_slot, dev.v_slot, cells,
                                  dev.selected, dev.counts, kScale, selection_max, workspace);
  }

  CudaBackend cuda_ = CudaBackend::create().value();
  DeviceArena arena_ = DeviceArena::create(cuda_.allocator(), std::size_t{3} << 30).value();
};

// The cells the kernel passes through for each token's tile: the union of the tile's selections.
std::vector<std::int64_t> listed_cells(const std::vector<std::vector<std::int32_t>>& cells) {
  std::vector<std::int64_t> listed(cells.size());
  for (std::size_t first = 0; first < cells.size(); first += kAttentionPrefillTileTokens) {
    std::set<std::int32_t> all;
    const std::size_t last =
        std::min(cells.size(), first + static_cast<std::size_t>(kAttentionPrefillTileTokens));
    for (std::size_t t = first; t < last; ++t) {
      all.insert(cells[t].begin(), cells[t].end());
    }
    std::fill(listed.begin() + static_cast<std::ptrdiff_t>(first),
              listed.begin() + static_cast<std::ptrdiff_t>(last),
              static_cast<std::int64_t>(all.size()));
  }
  return listed;
}

TEST_F(AttentionPrefillGpuTest, WithinTheRoundingBoundAndNoFurtherThanLlamaCpp) {
  const std::vector<Case> cases = {
      {0, 100, 4096, 1},     // every position, a partial last tile
      {300, 37, 4096, 1},    // a run that starts mid-sequence
      {3072, 1024, 4096, 9}, // the last 1024 tokens of a 4K prompt: past 2048 positions, sparse
      {40000, 64, 40960, 1}, // long context, where llama.cpp gathers the chosen cells too
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(describe(c));
    const Host host = make(c);
    const OnDevice dev = upload_case(c, host);
    Status status = run(c, dev, dev.slots);
    ASSERT_TRUE(status.is_ok()) << status.to_string();
    status = run_ggml(c, dev);
    ASSERT_TRUE(status.is_ok()) << status.to_string();
    const std::vector<float> got = download(dev.out);
    const std::vector<float> ggml = download(dev.out_ggml);
    const std::vector<std::int64_t> listed = listed_cells(host.cells);

    const testing::SparseAttentionInputs in{kHeads, kKvHeads, kDim, kScale, host.q, host.k, host.v};
    std::size_t checked = 0;
    std::size_t over = 0;
    double worst = 0.0;  // the largest error as a share of its bound
    double sum_sq = 0.0; // squared errors of this kernel and of llama.cpp's
    double sum_sq_ggml = 0.0;
    double largest_bound = 0.0;
    for (std::int64_t t = 0; t < c.n; ++t) {
      if (t % c.check_every != 0 && t != c.n - 1) {
        continue;
      }
      const auto& cells = host.cells[static_cast<std::size_t>(t)];
      const std::int64_t n_listed = listed[static_cast<std::size_t>(t)];
      // the chunks, and the merge of a split item
      const std::int64_t chunks = (n_listed + 31) / 32 + 1;
      for (std::int64_t h = 0; h < kHeads; ++h) {
        const testing::SparseAttentionRow row =
            testing::sparse_attention_row(in, t, h, cells, n_listed, chunks);
        for (std::int64_t d = 0; d < kDim; ++d) {
          const std::size_t i = static_cast<std::size_t>((t * kHeads + h) * kDim + d);
          const double err = std::fabs(got[i] - row.want[static_cast<std::size_t>(d)]);
          const double err_ggml = std::fabs(ggml[i] - row.want[static_cast<std::size_t>(d)]);
          const double bound = row.bound[static_cast<std::size_t>(d)];
          over += !(err <= bound) ? 1 : 0;
          worst = std::max(worst, err / bound);
          sum_sq += err * err;
          sum_sq_ggml += err_ggml * err_ggml;
          largest_bound = std::max(largest_bound, bound);
          ++checked;
        }
      }
    }
    const double rms = std::sqrt(sum_sq / static_cast<double>(checked));
    const double rms_ggml = std::sqrt(sum_sq_ggml / static_cast<double>(checked));
    EXPECT_EQ(over, 0u) << "of " << checked << " values outside the bound";
    EXPECT_LE(rms, rms_ggml) << "rms error against float64, this kernel and llama.cpp's";
    std::printf("  %s: largest error %.3f of its bound, largest bound %.3g, rms error %.3g "
                "(llama.cpp %.3g)\n",
                describe(c).c_str(), worst, largest_bound, rms, rms_ggml);
  }
}

// Over a q4_0 cache the kernel reads each listed cell as its float16 dequantization, so it gives
// exactly what it gives over a float16 cache holding those values. The other slot's blocks scale
// NaN, so a read of the wrong slot shows.
TEST_F(AttentionPrefillGpuTest, Q4CacheReadsAsItsFloat16Values) {
  for (const Case& c : {Case{0, 100, 4096, 1}, Case{3072, 1024, 4096, 1}}) {
    SCOPED_TRACE(describe(c));
    const Host host = make(c);
    OnDevice dev = upload_case(c, host);
    const std::int64_t head_bytes = q4_0_bytes(kDim);
    const std::size_t slot_cells = static_cast<std::size_t>(c.capacity * kKvHeads);
    std::mt19937 random(17);
    std::uniform_int_distribution<int> byte(0, 255);
    std::normal_distribution<float> scale(0.0f, 0.3f);
    std::vector<std::uint8_t> k4(slot_cells * kSlots * static_cast<std::size_t>(head_bytes));
    std::vector<std::uint8_t> v4(k4.size());
    std::vector<std::uint16_t> k16(slot_cells * kSlots * kDim, 0x7e00);
    std::vector<std::uint16_t> v16(k16.size(), 0x7e00);
    for (std::size_t s = 0; s < static_cast<std::size_t>(kSlots); ++s) {
      for (std::size_t cell = 0; cell < slot_cells; ++cell) {
        for (std::int64_t b = 0; b < kDim / kQ4_0BlockValues; ++b) {
          for (auto* pair : {&k4, &v4}) {
            std::uint8_t* block = pair->data() + ((s * slot_cells + cell) * head_bytes +
                                                  static_cast<std::size_t>(b * kQ4_0BlockBytes));
            const std::uint16_t d =
                s == static_cast<std::size_t>(kSlot) ? float_to_f16_bits(scale(random)) : 0x7e00;
            std::memcpy(block, &d, 2);
            for (int j = 0; j < 16; ++j) {
              block[2 + j] = static_cast<std::uint8_t>(byte(random));
            }
            auto& half = pair == &k4 ? k16 : v16;
            for (int j = 0; j < 32; ++j) {
              const int q = (block[2 + j % 16] >> (4 * (j / 16))) & 0xF;
              half[(s * slot_cells + cell) * kDim + static_cast<std::size_t>(b * 32 + j)] =
                  float_to_f16_bits(static_cast<float>(q - 8) * f16_bits_to_float(d));
            }
          }
        }
      }
    }
    const Dims cache16({kSlots, c.capacity, kKvHeads, kDim});
    const Dims cache4({kSlots, c.capacity, kKvHeads, head_bytes});
    dev.k = upload(k16, DType::kF16, cache16);
    dev.v = upload(v16, DType::kF16, cache16);
    const TensorView k_q4 = upload(k4, DType::kU8, cache4);
    const TensorView v_q4 = upload(v4, DType::kU8, cache4);
    Status status = run(c, dev, dev.slots);
    ASSERT_TRUE(status.is_ok()) << status.to_string();
    const std::int64_t bytes = attention_prefill_workspace_bytes(cuda_, c.n, kWidth, c.capacity);
    const TensorView workspace = zeros(DType::kU8, Dims({bytes}), bytes);
    status = attention_prefill_q4kv(cuda_, dev.out_ggml, dev.q, k_q4, v_q4, dev.slots, dev.selected,
                                    dev.counts, kScale, workspace);
    ASSERT_TRUE(status.is_ok()) << status.to_string();
    const std::vector<float> want = download(dev.out);
    const std::vector<float> got = download(dev.out_ggml);
    for (std::size_t i = 0; i < want.size(); ++i) {
      ASSERT_FALSE(std::isnan(want[i])) << "at " << i;
      ASSERT_EQ(std::memcmp(&got[i], &want[i], sizeof(float)), 0)
          << "at " << i << ": " << got[i] << " and " << want[i];
    }
  }
}

TEST_F(AttentionPrefillGpuTest, ASlotOutsideTheCacheGivesNaNRows) {
  const Case c{0, 20, 256, 1};
  const Host host = make(c);
  const OnDevice dev = upload_case(c, host);
  const TensorView bad = upload(std::vector<std::int32_t>(static_cast<std::size_t>(c.n), kSlots),
                                DType::kI32, Dims({c.n}));
  const Status status = run(c, dev, bad);
  ASSERT_TRUE(status.is_ok()) << status.to_string();
  for (float x : download(dev.out)) {
    ASSERT_TRUE(std::isnan(x));
  }
}

} // namespace
} // namespace cookillm
