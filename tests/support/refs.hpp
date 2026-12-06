#pragma once

// Reference tensors written by tools/ref/make_refs.sh, located through host.env, and helpers for
// comparing kernels with them.

#include "core/status.hpp"
#include "support/npy.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace cookillm::testing {

// The layers make_refs.sh writes references for: down_proj (in 17408, out 5120) and gate_proj
// (in 5120, out 17408) of layer 0.
inline constexpr const char* kDownProj = "model.language_model.layers.0.mlp.down_proj";
inline constexpr const char* kGateProj = "model.language_model.layers.0.mlp.gate_proj";

// Tolerance for a bf16 output against the float32 reference. Rounding the output to bf16 is off by
// at most 2^-9 relative; twice that leaves room for a different fp32 summation order. The absolute
// term, a fraction of the reference rms, covers outputs that cancel to near zero.
inline constexpr double kLinearRelative = 1.0 / 256;
inline constexpr double kLinearAbsoluteOfRms = 1e-3;

struct LinearRefs {
  std::string model_dir;
  NpyF32 x; // [rows, in], exactly bf16 values
  NpyF32 y; // [rows, out], float32
};

// The checkpoint directory from host.env, or kNotFound.
Result<std::string> model_dir();

// Reads COOKILLM_REF_DIR/<relative>. kNotFound says what is missing, for a test to skip with.
Result<NpyF32> load_ref(const std::string& relative);

// Reads the int4_linear references for `layer`. A kNotFound status says what is missing (host.env
// settings or reference files), for a test to skip with.
Result<LinearRefs> load_linear_refs(const std::string& layer);

// The Marlin-ordered scales for `layer`, [groups, out], exactly bf16 values.
Result<NpyF32> load_marlin_scales_ref(const std::string& layer);

// The first `rows` rows of x as bf16 bits.
std::vector<std::uint16_t> bf16_rows(const NpyF32& x, std::int64_t rows);

// All of x as bf16 bits; the values must be exact bf16.
std::vector<std::uint16_t> bf16_values(const NpyF32& x);

// All of x as int32; the values must be integers.
std::vector<std::int32_t> int32_values(const NpyF32& x);

// bf16 bits to float.
std::vector<float> to_float(std::span<const std::uint16_t> bits);

} // namespace cookillm::testing
