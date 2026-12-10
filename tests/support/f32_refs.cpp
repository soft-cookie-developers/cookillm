#include "support/f32_refs.hpp"

#include "io/gguf_checkpoint.hpp"
#include "io/json_file.hpp"

#include <filesystem>

namespace cookillm::testing {

Result<std::vector<F32Ref>> load_f32_refs() {
  RefDir r;
  COOKILLM_ASSIGN_OR_RETURN(r, open_ref_dir("f32_llamacpp", "tools/ref/make_f32_refs.sh"));

  std::vector<F32Ref> refs;
  for (const std::filesystem::path& manifest_path : r.manifests) {
    nlohmann::json manifest;
    COOKILLM_ASSIGN_OR_RETURN(manifest, read_json_file(manifest_path.string()));
    F32Ref ref;
    const std::string type = manifest.at("type").get<std::string>();
    if (type != "BF16" && type != "F32") {
      return Status(StatusCode::kParseError, manifest_path.string() + ": unknown type " + type);
    }
    ref.dtype = type == "BF16" ? DType::kBF16 : DType::kF32;
    const std::string stem = manifest.at("stem").get<std::string>();
    ref.tensor = manifest.at("tensor").get<std::string>();
    ref.rows = manifest.at("rows").get<std::int64_t>();
    ref.cols = manifest.at("cols").get<std::int64_t>();
    COOKILLM_RETURN_IF_ERROR(
        append_rows(r.checkpoint, ref.tensor, 0, ref.rows,
                    ref.cols * static_cast<std::int64_t>(dtype_size(ref.dtype)), ref.weights));
    for (const auto& n_json : manifest.at("n")) {
      const auto n = n_json.get<std::int64_t>();
      ProductCase c;
      COOKILLM_ASSIGN_OR_RETURN(c, read_case(r.dir / (stem + ".n" + std::to_string(n)), 1, n));
      ref.cases.push_back(std::move(c));
    }
    refs.push_back(std::move(ref));
  }
  return refs;
}

} // namespace cookillm::testing
