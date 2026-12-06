#pragma once

// Checks shared by the host and GPU model tests.

#include "core/backend.hpp"
#include "model/model.hpp"

#include <cstdint>
#include <vector>

namespace cookillm::testing {

// Runs two sequences through one Generator, `a` starting a step before `b` and the batch order
// alternating, then removes `a` and runs `b`'s tokens again as a new sequence in the freed slot.
// Each sequence's logits must equal those of running it alone in a fresh generator, bit for bit:
// rows of a batch are computed independently, so sharing a step, a cache and reused slots and
// blocks must change nothing. Reports failures through gtest.
void expect_sequences_kept_apart(Backend& backend, const Model& model,
                                 const std::vector<std::int32_t>& a,
                                 const std::vector<std::int32_t>& b);

} // namespace cookillm::testing
