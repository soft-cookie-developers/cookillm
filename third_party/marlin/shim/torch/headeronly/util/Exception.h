// Stand-in for the one PyTorch header the vendored vLLM sources include. scalar_type.hpp uses
// STD_TORCH_CHECK only to reject malformed type descriptions in constexpr constructors. Every type
// cookiLLM instantiates is a compile-time constant that passes those checks, so a failure here is a
// programming error: it traps instead of throwing a torch exception.
#pragma once

#include <cstdlib>

namespace cookillm_marlin_shim {

#if defined(__CUDACC__)
__host__ __device__
#endif
    [[noreturn]] inline void
    check_failed() {
#if defined(__CUDA_ARCH__)
  __trap();
#else
  std::abort();
#endif
}

} // namespace cookillm_marlin_shim

#define STD_TORCH_CHECK(cond, ...) ((cond) ? static_cast<void>(0) : ::cookillm_marlin_shim::check_failed())
