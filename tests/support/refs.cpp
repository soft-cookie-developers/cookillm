#include "support/refs.hpp"

#include "core/half.hpp"
#include "support/host_env.hpp"

#include <filesystem>

namespace cookillm::testing {
namespace {

Result<std::string> ref_dir() {
  const std::string dir = host_env("COOKILLM_REF_DIR");
  if (dir.empty()) {
    return Status(StatusCode::kNotFound, "COOKILLM_REF_DIR not set in host.env");
  }
  return dir;
}

Result<NpyF32> read_ref(const std::string& path) {
  if (!std::filesystem::exists(path)) {
    return Status(StatusCode::kNotFound, path + " missing; run tools/ref/make_refs.sh");
  }
  return read_npy_f32(path);
}

} // namespace

Result<std::string> model_dir() {
  const std::string dir = host_env("COOKILLM_MODEL_DIR");
  if (dir.empty()) {
    return Status(StatusCode::kNotFound, "COOKILLM_MODEL_DIR not set in host.env");
  }
  return dir;
}

Result<NpyF32> load_ref(const std::string& relative) {
  std::string dir;
  COOKILLM_ASSIGN_OR_RETURN(dir, ref_dir());
  return read_ref(dir + "/" + relative);
}

Result<LinearRefs> load_linear_refs(const std::string& layer) {
  LinearRefs refs;
  COOKILLM_ASSIGN_OR_RETURN(refs.model_dir, model_dir());
  std::string dir;
  COOKILLM_ASSIGN_OR_RETURN(dir, ref_dir());
  COOKILLM_ASSIGN_OR_RETURN(refs.x, read_ref(dir + "/int4_linear/" + layer + ".x.npy"));
  COOKILLM_ASSIGN_OR_RETURN(refs.y, read_ref(dir + "/int4_linear/" + layer + ".y.npy"));
  return refs;
}

Result<NpyF32> load_marlin_scales_ref(const std::string& layer) {
  std::string dir;
  COOKILLM_ASSIGN_OR_RETURN(dir, ref_dir());
  return read_ref(dir + "/marlin_scales/" + layer + ".npy");
}

std::vector<std::uint16_t> bf16_rows(const NpyF32& x, std::int64_t rows) {
  const std::size_t count = static_cast<std::size_t>(rows * x.shape[1]);
  std::vector<std::uint16_t> bits(count);
  for (std::size_t i = 0; i < count; ++i) {
    bits[i] = float_to_bf16_bits(x.values[i]);
  }
  return bits;
}

std::vector<std::uint16_t> bf16_values(const NpyF32& x) {
  std::vector<std::uint16_t> bits(x.values.size());
  for (std::size_t i = 0; i < bits.size(); ++i) {
    bits[i] = float_to_bf16_bits(x.values[i]);
  }
  return bits;
}

std::vector<std::int32_t> int32_values(const NpyF32& x) {
  std::vector<std::int32_t> values(x.values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<std::int32_t>(x.values[i]);
  }
  return values;
}

std::vector<float> to_float(std::span<const std::uint16_t> bits) {
  std::vector<float> values(bits.size());
  for (std::size_t i = 0; i < bits.size(); ++i) {
    values[i] = bf16_bits_to_float(bits[i]);
  }
  return values;
}

} // namespace cookillm::testing
