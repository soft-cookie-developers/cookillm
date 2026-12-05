// Explicit instantiations of the vendored Marlin kernel template for thread_m_blocks == 1. Split
// by batch size so the slow template compiles in parallel.

#include "kernels/cuda/marlin/marlin_configs.hpp"

#include <marlin/kernel.h>
#include <marlin/marlin_template.h>

namespace marlin {

#define COOKILLM_INSTANTIATE(threads, m_blocks, n_blocks, k_blocks, m8)                            \
  template __global__ void COOKILLM_MARLIN_KERNEL(threads, m_blocks, n_blocks, k_blocks,           \
                                                  m8)(MARLIN_KERNEL_PARAMS);

COOKILLM_MARLIN_CONFIGS_M1(COOKILLM_INSTANTIATE)

#undef COOKILLM_INSTANTIATE

} // namespace marlin
