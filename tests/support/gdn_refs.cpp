#include "support/gdn_refs.hpp"

#include "io/json_file.hpp"
#include "support/kernel_refs.hpp"

#include <cstring>
#include <string>

namespace cookillm::testing {
namespace {

Result<std::vector<float>> read_floats(const GgufCheckpoint& checkpoint, const std::string& name,
                                       std::int64_t count) {
  std::vector<std::uint8_t> bytes;
  COOKILLM_RETURN_IF_ERROR(
      append_rows(checkpoint, name, 0, 1, count * static_cast<std::int64_t>(sizeof(float)), bytes));
  std::vector<float> values(static_cast<std::size_t>(count));
  std::memcpy(values.data(), bytes.data(), bytes.size());
  return values;
}

} // namespace

Result<GdnRef> load_gdn_ref() {
  RefDir r;
  COOKILLM_ASSIGN_OR_RETURN(r, open_ref_dir("gdn_llamacpp", "tools/ref/make_gdn_refs.sh"));
  nlohmann::json manifest;
  COOKILLM_ASSIGN_OR_RETURN(manifest, read_json_file((r.dir / "gdn.json").string()));
  GdnRef ref;
  ref.key_heads = manifest.at("key_heads").get<std::int64_t>();
  ref.value_heads = manifest.at("value_heads").get<std::int64_t>();
  ref.dim = manifest.at("dim").get<std::int64_t>();
  ref.eps = manifest.at("eps").get<float>();
  COOKILLM_ASSIGN_OR_RETURN(
      ref.dt_bias,
      read_floats(r.checkpoint, manifest.at("dt_bias").get<std::string>(), ref.value_heads));
  COOKILLM_ASSIGN_OR_RETURN(
      ref.a, read_floats(r.checkpoint, manifest.at("a").get<std::string>(), ref.value_heads));
  for (const auto& n_json : manifest.at("n")) {
    GdnCase c;
    c.n = n_json.get<std::int64_t>();
    const std::filesystem::path stem = r.dir / ("gdn.n" + std::to_string(c.n));
    const auto read = [&](const char* part, NpyF32& into) -> Status {
      COOKILLM_ASSIGN_OR_RETURN(into, read_npy_f32(stem.string() + "." + part + ".npy"));
      return Status::ok();
    };
    COOKILLM_RETURN_IF_ERROR(read("conv", c.conv));
    COOKILLM_RETURN_IF_ERROR(read("ba", c.ba));
    COOKILLM_RETURN_IF_ERROR(read("state", c.state));
    COOKILLM_RETURN_IF_ERROR(read("out", c.out));
    COOKILLM_RETURN_IF_ERROR(read("state_out", c.state_out));
    ref.cases.push_back(std::move(c));
  }
  return ref;
}

} // namespace cookillm::testing
