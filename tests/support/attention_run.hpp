#pragma once

// Running a full attention layer through a decode schedule on any backend, for the host and GPU
// layer tests.

#include "core/backend.hpp"
#include "core/device_arena.hpp"
#include "core/status.hpp"
#include "model/full_attention.hpp"
#include "support/decode_plan.hpp"
#include "support/npy.hpp"

#include <vector>

namespace cookillm::testing {

// Decodes `steps`, each a batch of (sequence, token) entries, where token t of every sequence has
// input row t of x (BF16 values as float32 [tokens, hidden]). Returns, per sequence, the layer's
// output rows in token order. Device memory for the batch tensors comes from `scratch`.
Result<std::vector<std::vector<float>>>
run_attention_decode(Backend& backend, const FullAttention& attention, const KvCacheLayer& cache,
                     const DecodePlan& plan,
                     const std::vector<std::vector<DecodePlan::Entry>>& steps, const NpyF32& x,
                     int seqs, DeviceArena& scratch);

} // namespace cookillm::testing
