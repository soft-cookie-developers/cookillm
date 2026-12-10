// Times one layer's prompt attention over a whole prompt, by attention_prefill_f16kv and by
// llama.cpp's flash attention (attention_prefill_ggml), on synthetic inputs of Qwen4's shape: the
// prompt is fed in steps of `step` tokens, each token choosing its cells as qsa_select does, with
// neighbouring tokens choosing mostly the same blocks.
//
//   cookillm-bench-attention-prefill <prompt tokens>... [--step N] [--repeats N]

#include "core/cuda_backend.hpp"
#include "core/device_arena.hpp"
#include "core/half.hpp"
#include "kernels/attention_prefill_f16kv.hpp"
#include "kernels/attention_prefill_ggml.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace cookillm {
namespace {

constexpr std::int64_t kHeads = 16;
constexpr std::int64_t kKvHeads = 2;
constexpr std::int64_t kDim = 256;
constexpr std::int64_t kTopK = 2048;
constexpr int kRatio = 4;
constexpr std::int64_t kWidth = kTopK + kRatio - 1;
constexpr float kScale = 0.0625f;

[[noreturn]] void fail(const std::string& what) {
  std::fprintf(stderr, "cookillm-bench-attention-prefill: %s\n", what.c_str());
  std::exit(1);
}

template <typename T> T check(Result<T> result) {
  if (!result.is_ok()) {
    fail(result.status().to_string());
  }
  return std::move(result).value();
}

void check(const Status& status) {
  if (!status.is_ok()) {
    fail(status.to_string());
  }
}

// Rows of `selected` (width kWidth) and `counts` for tokens start to start + n - 1.
void select(std::int64_t start, std::int64_t n, std::mt19937& random,
            std::vector<std::int32_t>& selected, std::vector<std::int32_t>& counts) {
  std::normal_distribution<double> normal(0.0, 1.0);
  const std::int64_t most_blocks = (start + n) / kRatio;
  std::vector<double> merit(static_cast<std::size_t>(most_blocks + 1));
  for (double& m : merit) {
    m = normal(random);
  }
  selected.assign(static_cast<std::size_t>(n * kWidth), 0);
  counts.assign(static_cast<std::size_t>(n), 0);
  std::vector<std::pair<double, std::int32_t>> ranked;
  for (std::int64_t t = 0; t < n; ++t) {
    const std::int64_t position = start + t;
    const std::int64_t blocks = (position + 1) / kRatio;
    std::int32_t* row = selected.data() + t * kWidth;
    std::int64_t count = 0;
    if (blocks <= kTopK / kRatio) {
      for (std::int64_t p = 0; p <= position; ++p) {
        row[count++] = static_cast<std::int32_t>(p);
      }
    } else {
      ranked.clear();
      for (std::int32_t b = 0; b < blocks; ++b) {
        ranked.emplace_back(-(merit[static_cast<std::size_t>(b)] + 0.3 * normal(random)), b);
      }
      std::nth_element(ranked.begin(), ranked.begin() + kTopK / kRatio, ranked.end());
      std::vector<std::int32_t> chosen;
      for (std::int64_t i = 0; i < kTopK / kRatio; ++i) {
        chosen.push_back(ranked[static_cast<std::size_t>(i)].second);
      }
      std::sort(chosen.begin(), chosen.end());
      for (std::int32_t b : chosen) {
        for (int j = 0; j < kRatio; ++j) {
          row[count++] = b * kRatio + j;
        }
      }
      for (std::int64_t p = blocks * kRatio; p <= position; ++p) {
        row[count++] = static_cast<std::int32_t>(p);
      }
    }
    counts[static_cast<std::size_t>(t)] = static_cast<std::int32_t>(count);
  }
}

// The cells a tile of the kernel passes through, summed over the tiles.
std::int64_t listed_cells(const std::vector<std::int32_t>& selected,
                          const std::vector<std::int32_t>& counts) {
  std::int64_t listed = 0;
  const auto n = static_cast<std::int64_t>(counts.size());
  for (std::int64_t first = 0; first < n; first += kAttentionPrefillTileTokens) {
    std::set<std::int32_t> all;
    for (std::int64_t t = first; t < std::min(n, first + kAttentionPrefillTileTokens); ++t) {
      const std::int32_t* row = selected.data() + t * kWidth;
      all.insert(row, row + counts[static_cast<std::size_t>(t)]);
    }
    listed += static_cast<std::int64_t>(all.size());
  }
  return listed;
}

float time_ms(CudaBackend& backend, int repeats, const std::function<Status()>& enqueue) {
  cudaEvent_t begin;
  cudaEvent_t end;
  cudaEventCreate(&begin);
  cudaEventCreate(&end);
  check(enqueue()); // first launch sets the kernels up
  float best = 1e30f;
  for (int r = 0; r < repeats; ++r) {
    cudaEventRecord(begin, backend.stream());
    check(enqueue());
    cudaEventRecord(end, backend.stream());
    cudaEventSynchronize(end);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, begin, end);
    best = std::min(best, ms);
  }
  cudaEventDestroy(begin);
  cudaEventDestroy(end);
  return best;
}

void bench(CudaBackend& backend, std::int64_t prompt, std::int64_t step, int repeats) {
  DeviceArena arena = check(DeviceArena::create(backend.allocator(), std::size_t{6} << 30));
  const std::int64_t capacity = prompt;
  std::mt19937 random(static_cast<std::uint32_t>(prompt));
  std::normal_distribution<float> normal(0.0f, 1.0f);

  const auto device = [&](std::size_t bytes) { return check(arena.allocate(bytes)); };
  const auto view = [&](void* data, DType dtype, const Dims& shape) {
    return check(TensorView::contiguous(data, dtype, shape, Device::kCuda));
  };
  const std::size_t cache_values = static_cast<std::size_t>(capacity * kKvHeads * kDim);
  std::vector<std::uint16_t> host_cache(cache_values);
  const TensorView k =
      view(device(cache_values * 2), DType::kF16, Dims({1, capacity, kKvHeads, kDim}));
  const TensorView v =
      view(device(cache_values * 2), DType::kF16, Dims({1, capacity, kKvHeads, kDim}));
  for (const TensorView* cache : {&k, &v}) {
    for (std::uint16_t& x : host_cache) {
      x = float_to_f16_bits(normal(random));
    }
    check(backend.copy_to_device(cache->data(), host_cache.data(), cache_values * 2));
  }
  const TensorView k_slot = view(k.data(), DType::kF16, Dims({capacity, kKvHeads, kDim}));
  const TensorView v_slot = view(v.data(), DType::kF16, Dims({capacity, kKvHeads, kDim}));

  std::vector<float> host_q(static_cast<std::size_t>(step * kHeads * kDim));
  for (float& x : host_q) {
    x = 2.0f * normal(random);
  }
  const TensorView q_all = view(device(host_q.size() * 4), DType::kF32, Dims({step, kHeads, kDim}));
  check(backend.copy_to_device(q_all.data(), host_q.data(), host_q.size() * 4));
  const TensorView out_all =
      view(device(host_q.size() * 4), DType::kF32, Dims({step, kHeads, kDim}));
  const TensorView slots_all =
      view(device(static_cast<std::size_t>(step) * 4), DType::kI32, Dims({step}));
  check(backend.fill_zero(slots_all.data(), static_cast<std::size_t>(step) * 4));
  const TensorView selected_all =
      view(device(static_cast<std::size_t>(step * kWidth) * 4), DType::kI32, Dims({step, kWidth}));
  const TensorView counts_all =
      view(device(static_cast<std::size_t>(step) * 4), DType::kI32, Dims({step}));
  const std::int64_t own_bytes = attention_prefill_workspace_bytes(backend, step, kWidth, capacity);
  const std::int64_t ggml_bytes = attention_prefill_ggml_workspace_bytes(
      backend, step, kHeads, kKvHeads, kDim, attention_prefill_ggml_cells(prompt, capacity),
      attention_prefill_ggml_selection_max(prompt, kTopK, kRatio));
  const std::int64_t workspace_bytes = std::max(own_bytes, ggml_bytes);
  void* workspace_data = device(static_cast<std::size_t>(workspace_bytes));

  double own_ms = 0.0;
  double ggml_ms = 0.0;
  std::int64_t listed = 0;
  std::int64_t chosen = 0;
  std::vector<std::int32_t> selected;
  std::vector<std::int32_t> counts;
  for (std::int64_t start = 0; start < prompt; start += step) {
    const std::int64_t n = std::min(step, prompt - start);
    select(start, n, random, selected, counts);
    listed += listed_cells(selected, counts);
    chosen += std::accumulate(counts.begin(), counts.end(), std::int64_t{0});
    check(backend.copy_to_device(selected_all.data(), selected.data(), selected.size() * 4));
    check(backend.copy_to_device(counts_all.data(), counts.data(), counts.size() * 4));
    const auto rows = [&](const TensorView& all, const Dims& shape) {
      return view(all.data(), all.dtype(), shape);
    };
    const TensorView q = rows(q_all, Dims({n, kHeads, kDim}));
    const TensorView out = rows(out_all, Dims({n, kHeads, kDim}));
    const TensorView slots = rows(slots_all, Dims({n}));
    const TensorView sel = rows(selected_all, Dims({n, kWidth}));
    const TensorView cnt = rows(counts_all, Dims({n}));
    const TensorView workspace = view(workspace_data, DType::kU8, Dims({workspace_bytes}));
    own_ms += time_ms(backend, repeats, [&] {
      return attention_prefill_f16kv(backend, out, q, k, v, slots, sel, cnt, kScale, workspace);
    });
    const std::int64_t end = start + n;
    const std::int64_t cells = attention_prefill_ggml_cells(end, capacity);
    const std::int64_t selection_max = attention_prefill_ggml_selection_max(end, kTopK, kRatio);
    ggml_ms += time_ms(backend, repeats, [&] {
      return attention_prefill_ggml(backend, out, q, k_slot, v_slot, cells, sel, cnt, kScale,
                                    selection_max, workspace);
    });
  }
  std::printf("%8lld tokens: this kernel %8.2f ms per layer, llama.cpp %8.2f ms (%.2fx); "
              "%.0f cells chosen per token, %.0f passed per token in tiles of %lld\n",
              static_cast<long long>(prompt), own_ms, ggml_ms, ggml_ms / own_ms,
              static_cast<double>(chosen) / static_cast<double>(prompt),
              static_cast<double>(listed) * kAttentionPrefillTileTokens /
                  static_cast<double>(prompt),
              static_cast<long long>(kAttentionPrefillTileTokens));
}

} // namespace
} // namespace cookillm

int main(int argc, char** argv) {
  using namespace cookillm;
  std::vector<std::int64_t> prompts;
  std::int64_t step = 1024;
  int repeats = 3;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if ((arg == "--step" || arg == "--repeats") && i + 1 < argc) {
      const long long value = std::atoll(argv[++i]);
      if (arg == "--step") {
        step = value;
      } else {
        repeats = static_cast<int>(value);
      }
    } else {
      prompts.push_back(std::atoll(arg.c_str()));
    }
  }
  if (prompts.empty() || step < 2 || repeats < 1) {
    fail("usage: cookillm-bench-attention-prefill <prompt tokens>... [--step N] [--repeats N]");
  }
  CudaBackend backend = check(CudaBackend::create());
  if (!attention_prefill_supported(backend, kHeads, kKvHeads, kDim)) {
    fail("the kernel does not run on this device");
  }
  for (std::int64_t prompt : prompts) {
    bench(backend, prompt, step, repeats);
  }
  return 0;
}
