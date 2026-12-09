#pragma once

// References written by tools/ref/make_gdn_refs.sh: llama.cpp's gated delta rule over runs of one
// sequence's tokens, through its chunked kernel, with ssm_dt and ssm_a read back from the
// checkpoint named in host.env.

#include "core/status.hpp"
#include "support/npy.hpp"

#include <cstdint>
#include <vector>

namespace cookillm::testing {

struct GdnCase {
  std::int64_t n = 0;
  NpyF32 conv;      // [n, channels], the convolved q, k and v rows
  NpyF32 ba;        // [n, 2 * value_heads], beta rows then alpha rows
  NpyF32 state;     // [value_heads, dim, dim], before the run
  NpyF32 out;       // [n, value_heads, dim]
  NpyF32 state_out; // [value_heads, dim, dim], after the run
};

struct GdnRef {
  std::int64_t key_heads = 0;
  std::int64_t value_heads = 0;
  std::int64_t dim = 0;
  float eps = 0.0f;
  std::vector<float> dt_bias; // [value_heads]
  std::vector<float> a;       // [value_heads]
  std::vector<GdnCase> cases;
};

// kNotFound says what is missing (host.env settings or reference files), for a test to skip with.
Result<GdnRef> load_gdn_ref();

} // namespace cookillm::testing
