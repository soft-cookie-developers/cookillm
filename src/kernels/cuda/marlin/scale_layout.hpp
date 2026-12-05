#pragma once

// Where each Marlin scale comes from. Adapted from marlin_permute_scales() in vLLM v0.28.0
// (vllm/model_executor/layers/quantization/utils/marlin_utils.py), Apache License 2.0; see
// third_party/marlin/README.md.
//
// The checkpoint stores scales as [n, groups]: one row per output feature. Marlin wants them as
// [groups, n] with every run of 64 consecutive entries reordered so that position 8 * i + j holds
// entry i + 8 * j of the run, which is the order its threads read them in.

#include <cstdint>

#if defined(__CUDACC__)
#define COOKILLM_MARLIN_HOST_DEVICE __host__ __device__
#else
#define COOKILLM_MARLIN_HOST_DEVICE
#endif

namespace cookillm::marlin_layout {

// For position `index` of the Marlin scale array [groups, n], row-major, the position in the
// checkpoint array [n, groups], row-major, whose value goes there. `n` must be a multiple of 64.
COOKILLM_MARLIN_HOST_DEVICE inline std::int64_t scale_source(std::int64_t index, std::int64_t n,
                                                             std::int64_t groups) {
  const std::int64_t run = index / 64;
  const std::int64_t within = index % 64;
  // Position 8 * i + j of a run takes entry i + 8 * j.
  const std::int64_t transposed = run * 64 + (within / 8) + 8 * (within % 8);
  // `transposed` indexes [groups, n]; read the same element from [n, groups].
  const std::int64_t group = transposed / n;
  const std::int64_t feature = transposed % n;
  return feature * groups + group;
}

} // namespace cookillm::marlin_layout

#undef COOKILLM_MARLIN_HOST_DEVICE
