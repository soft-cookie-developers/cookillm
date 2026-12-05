#pragma once

// The Marlin kernel variants cookiLLM builds: bf16 activations, outputs and scales, uint4b8
// weights (int4 stored as q + 8), groups of 128 (8 blocks of 16 along K), no zero points, 4
// pipeline stages. Each line is X(threads, thread_m_blocks, thread_n_blocks, thread_k_blocks,
// m_block_size_8), the same set vLLM's generate_kernels.py emits for this type combination.
//
// Small batches (thread_m_blocks 1, with or without the 8-row variant) use thread tiles
// (k, n) = (128, 128) with 256 threads, (64, 128) or (128, 64) with 128 threads. Larger batches use
// (64, 256) with 256 threads, (64, 128) or (128, 64) with 128 threads.

#define COOKILLM_MARLIN_CONFIGS_M1(X)                                                              \
  X(256, 1, 8, 8, true)                                                                            \
  X(128, 1, 8, 4, true)                                                                            \
  X(128, 1, 4, 8, true)                                                                            \
  X(256, 1, 8, 8, false)                                                                           \
  X(128, 1, 8, 4, false)                                                                           \
  X(128, 1, 4, 8, false)

#define COOKILLM_MARLIN_CONFIGS_LARGE(X, M)                                                        \
  X(256, M, 16, 4, false)                                                                          \
  X(128, M, 8, 4, false)                                                                           \
  X(128, M, 4, 8, false)

#define COOKILLM_MARLIN_CONFIGS_M2(X) COOKILLM_MARLIN_CONFIGS_LARGE(X, 2)
#define COOKILLM_MARLIN_CONFIGS_M3(X) COOKILLM_MARLIN_CONFIGS_LARGE(X, 3)
#define COOKILLM_MARLIN_CONFIGS_M4(X) COOKILLM_MARLIN_CONFIGS_LARGE(X, 4)

#define COOKILLM_MARLIN_CONFIGS(X)                                                                 \
  COOKILLM_MARLIN_CONFIGS_M1(X)                                                                    \
  COOKILLM_MARLIN_CONFIGS_M2(X)                                                                    \
  COOKILLM_MARLIN_CONFIGS_M3(X)                                                                    \
  COOKILLM_MARLIN_CONFIGS_M4(X)

// The Marlin<...> specialization for one line above.
#define COOKILLM_MARLIN_KERNEL(threads, m_blocks, n_blocks, k_blocks, m8)                          \
  ::marlin::Marlin<vllm::kBFloat16.id(), vllm::kU4B8.id(), vllm::kBFloat16.id(),                   \
                   vllm::kBFloat16.id(), threads, m_blocks, n_blocks, k_blocks, m8, 4, 8, false>
