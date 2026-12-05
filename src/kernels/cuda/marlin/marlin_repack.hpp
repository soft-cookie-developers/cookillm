#pragma once

// Marlin weight repacking, adapted from vLLM; see marlin_repack.cu.

#include "core/cuda_backend.hpp"
#include "core/status.hpp"

#include <cstdint>

namespace cookillm::cuda::marlin_detail {

// Queues the repack of int4 weights in GPTQ layout, [size_k / 8, size_n] 32-bit words with eight
// consecutive k values per word, into Marlin's layout, [size_k / 16, size_n * 2] words. size_k must
// be a multiple of 16 and size_n a multiple of 64. Both pointers are device memory, 16-byte
// aligned, and must not overlap.
Status repack_gptq_int4(const CudaBackend& backend, const std::uint32_t* gptq,
                        std::uint32_t* marlin_out, int size_k, int size_n);

} // namespace cookillm::cuda::marlin_detail
