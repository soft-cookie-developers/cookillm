#pragma once

// Host implementation of the QSA indexer. Arguments are already checked by
// kernels/qsa_indexer.cpp; slots and positions are checked here, as they are read.

#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm::host {

Status qsa_write_keys(const TensorView& cache, const TensorView& keys, const TensorView& slots,
                      const TensorView& positions, const TensorView& norm, float eps, int ratio,
                      std::int64_t rotary_dim, float base);

Status qsa_select(const TensorView& selected, const TensorView& counts, const TensorView& q,
                  const TensorView& cache, const TensorView& slots, const TensorView& positions,
                  int ratio, std::int64_t top_k, float weight);

} // namespace cookillm::host
