// Choosing a Marlin kernel variant and launching it. The selection logic is adapted from
// marlin.cu in vLLM v0.28.0 (csrc/libtorch_stable/quantization/marlin/marlin.cu:
// get_scales_cache_size, get_kernel_cache_size, is_valid_config, determine_exec_config and
// marlin_mm), copyright contributors to the vLLM project, Marlin by Elias Frantar, Apache License
// 2.0 (see third_party/marlin/LICENSE). It is cut down to the one case cookiLLM builds: bf16
// activations and scales, uint4b8 weights, groups of 128, no act-order, no zero points, no bias,
// fp32 global reduction without atomics. The decisions and constants are vLLM's.

#include "core/cuda_check.hpp"
#include "kernels/cuda/marlin/marlin_configs.hpp"
#include "kernels/cuda/marlin/marlin_gemm.hpp"

#include <algorithm>
#include <marlin/kernel.h>
#include <span>
#include <string>

namespace cookillm::cuda::marlin_detail {
namespace {

using KernelFn = void (*)(MARLIN_KERNEL_PARAMS);

constexpr int kNumBits = 4;
constexpr int kGroupSize = 128;
// The built variants (marlin_configs.hpp) take scales in groups of 8 blocks of 16 along K.
static_assert(kGroupSize / 16 == 8);
constexpr int kStages = 4;

struct ThreadConfig {
  int thread_k = -1;
  int thread_n = -1;
  int num_threads = -1;

  bool valid() const { return thread_k != -1; }
};

// Ordered by priority, as in vLLM.
constexpr ThreadConfig kSmallBatchConfigs[] = {{128, 128, 256}, {64, 128, 128}, {128, 64, 128}};
constexpr ThreadConfig kLargeBatchConfigs[] = {{64, 256, 256}, {64, 128, 128}, {128, 64, 128}};

constexpr int div_ceil(int a, int b) {
  return (a + b - 1) / b;
}

// Shared memory for the scales of `stages` pipeline steps.
int scales_cache_size(const ThreadConfig& config) {
  const int tb_groups = div_ceil(config.thread_k, kGroupSize);
  return tb_groups * config.thread_n * 2 * kStages;
}

// Shared memory one block needs: A and B pipeline stages, the reduction buffer and the scales.
int kernel_cache_size(const ThreadConfig& config, int thread_m_blocks) {
  constexpr int pack_factor = 32 / kNumBits;
  const int tb_k = config.thread_k;
  const int tb_n = config.thread_n;
  const int tb_m = thread_m_blocks * 16;
  const int sh_a_size = kStages * (tb_m * tb_k) * 2;
  const int sh_b_size = kStages * (tb_k * tb_n / pack_factor) * 4;
  const int sh_red_size = tb_m * (tb_n + 8) * 2;
  const int sh_bias_size = tb_n * 2;
  int tmp_size = std::min(sh_b_size, sh_red_size) + sh_bias_size;
  tmp_size = std::max(std::max(sh_b_size, sh_red_size), tmp_size);
  return tmp_size + sh_a_size + scales_cache_size(config);
}

bool is_valid_config(const ThreadConfig& config, int thread_m_blocks, int n, int k,
                     int max_shared_mem) {
  if (!config.valid()) {
    return false;
  }
  if (k % config.thread_k != 0 || n % config.thread_n != 0) {
    return false;
  }
  if (config.thread_n < ::marlin::min_thread_n || config.thread_k < ::marlin::min_thread_k) {
    return false;
  }
  if (config.num_threads < 128) {
    return false;
  }
  return kernel_cache_size(config, thread_m_blocks) <= max_shared_mem;
}

// The built variant for these parameters, or nullptr when it was not built.
KernelFn select_kernel(int threads, int thread_m_blocks, int thread_n_blocks, int thread_k_blocks,
                       bool m_block_size_8) {
#define COOKILLM_SELECT(t, m, n, k, m8)                                                            \
  if (threads == t && thread_m_blocks == m && thread_n_blocks == n && thread_k_blocks == k &&      \
      m_block_size_8 == m8) {                                                                      \
    return COOKILLM_MARLIN_KERNEL(t, m, n, k, m8);                                                 \
  }
  COOKILLM_MARLIN_CONFIGS(COOKILLM_SELECT)
#undef COOKILLM_SELECT
  return nullptr;
}

ThreadConfig determine_config(int n, int k, int thread_m_blocks, bool m_block_size_8,
                              int max_shared_mem) {
  const std::span<const ThreadConfig> configs =
      thread_m_blocks > 1 ? std::span<const ThreadConfig>(kLargeBatchConfigs)
                          : std::span<const ThreadConfig>(kSmallBatchConfigs);
  for (const ThreadConfig& config : configs) {
    if (!is_valid_config(config, thread_m_blocks, n, k, max_shared_mem - 512)) {
      continue;
    }
    if (select_kernel(config.num_threads, thread_m_blocks, config.thread_n / 16,
                      config.thread_k / 16, m_block_size_8) == nullptr) {
      continue;
    }
    return config;
  }
  return {};
}

Status invalid(const std::string& what) {
  return Status(StatusCode::kInvalidArgument, "marlin_gemm: " + what);
}

std::string shape(int m, int n, int k) {
  return "m " + std::to_string(m) + ", n " + std::to_string(n) + ", k " + std::to_string(k);
}

} // namespace

std::size_t gemm_workspace_bytes(const CudaBackend& backend, int m) {
  const int sms = backend.properties().multiprocessor_count;
  const std::size_t locks = static_cast<std::size_t>(sms) * sizeof(int);
  // Rounded to 16 bytes so the fp32 buffer after the locks is aligned for 16-byte accesses.
  const std::size_t locks_aligned = (locks + 15) / 16 * 16;
  const int max_m_block_size = std::min((m + 15) / 16 * 16, 64);
  const std::size_t reduce =
      static_cast<std::size_t>(sms) * max_m_block_size * ::marlin::max_thread_n * sizeof(float);
  return locks_aligned + reduce;
}

Status marlin_gemm(const CudaBackend& backend, const GemmArgs& args) {
  const int m = args.m;
  const int n = args.n;
  const int k = args.k;
  if (m <= 0 || n <= 0 || k <= 0) {
    return invalid("empty problem: " + shape(m, n, k));
  }
  if (n % ::marlin::min_thread_n != 0 || k % kGroupSize != 0) {
    return invalid(shape(m, n, k) + ": n must be a multiple of 64 and k of 128");
  }
  const CudaDeviceProperties& device = backend.properties();
  if (device.compute_capability < 80) {
    return invalid("needs sm_80 or newer for bf16, found sm_" +
                   std::to_string(device.compute_capability));
  }
  const int sms = device.multiprocessor_count;
  const int max_shared_mem = device.max_shared_memory_per_block_optin;

  // The lock counters start at zero; the kernel returns them to zero when it finishes.
  auto* locks = static_cast<int*>(args.workspace);
  const std::size_t locks_aligned = (static_cast<std::size_t>(sms) * sizeof(int) + 15) / 16 * 16;
  auto* c_tmp = reinterpret_cast<int4*>(static_cast<char*>(args.workspace) + locks_aligned);
  COOKILLM_CUDA_RETURN_IF_ERROR(
      cudaMemsetAsync(locks, 0, static_cast<std::size_t>(sms) * sizeof(int), backend.stream()));

  const auto* a_ptr = static_cast<const int4*>(args.a);
  auto* c_ptr = static_cast<int4*>(args.c);
  const int lda = k;
  const int num_groups = k / kGroupSize;

  // Large batches are split into pieces of at most max_par * 64 rows, as in vLLM's marlin_mm.
  const int max_par = n <= 4096 ? 16 * 8 : 16;
  int rest_m = m;
  int max_thread_m_blocks = 4;
  while (rest_m > 0) {
    int par_count = rest_m / (max_thread_m_blocks * 16);
    par_count = std::min(par_count, max_par);
    const int m_split = par_count > 0 ? par_count * (max_thread_m_blocks * 16) : rest_m;
    const int thread_m_blocks = std::min(div_ceil(m_split, 16), max_thread_m_blocks);
    const bool m_block_size_8 = m_split <= 8;

    ThreadConfig config = determine_config(n, k, thread_m_blocks, m_block_size_8, max_shared_mem);
    if (config.valid() &&
        n / config.thread_n * div_ceil(m_split, thread_m_blocks * 16) * 4 <= sms &&
        is_valid_config({128, 64, 128}, thread_m_blocks, n, k, max_shared_mem)) {
      // Too few tiles to fill the GPU: the narrower tile gives more blocks.
      config = {128, 64, 128};
    }
    if (!config.valid()) {
      if (max_thread_m_blocks > 1) {
        --max_thread_m_blocks;
        continue;
      }
      return invalid("no kernel variant fits " + shape(m_split, n, k));
    }
    if (!is_valid_config(config, thread_m_blocks, n, k, max_shared_mem)) {
      return invalid("thread tile " + std::to_string(config.thread_k) + "x" +
                     std::to_string(config.thread_n) + " does not fit " + shape(m_split, n, k));
    }
    const KernelFn kernel = select_kernel(config.num_threads, thread_m_blocks, config.thread_n / 16,
                                          config.thread_k / 16, m_block_size_8);
    if (kernel == nullptr) {
      return invalid("kernel variant not built for " + shape(m_split, n, k));
    }

    COOKILLM_CUDA_RETURN_IF_ERROR(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, max_shared_mem));
    kernel<<<sms, config.num_threads, max_shared_mem, backend.stream()>>>(
        a_ptr, static_cast<const int4*>(args.b), c_ptr, c_tmp, /*b_bias_ptr=*/nullptr,
        /*a_scales_ptr=*/nullptr, static_cast<const int4*>(args.scales),
        /*global_scale_ptr=*/nullptr, /*zp_ptr=*/nullptr, /*g_idx=*/nullptr, num_groups, m_split, n,
        k, lda, locks, /*has_bias=*/false, /*use_atomic_add=*/false,
        /*use_fp32_reduce=*/true, max_shared_mem);
    COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());

    // Rows are 16-byte vectors of 8 bf16 values.
    a_ptr += static_cast<std::ptrdiff_t>(m_split) * (lda / 8);
    c_ptr += static_cast<std::ptrdiff_t>(m_split) * (n / 8);
    rest_m -= m_split;
  }
  return Status::ok();
}

} // namespace cookillm::cuda::marlin_detail
