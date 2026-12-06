#pragma once

// Host views straight into a mapped checkpoint, for host tests that read large tensors without
// copying them. The mapping is read-only: the views are for kernel inputs only.

#include "core/status.hpp"
#include "core/tensor_view.hpp"
#include "io/checkpoint.hpp"

#include <string>

namespace cookillm::testing {

// The checkpoint tensor `name` as a host view of its mapped bytes, valid while `checkpoint` is.
Result<TensorView> mapped_tensor(const ShardedCheckpoint& checkpoint, const std::string& name);

} // namespace cookillm::testing
