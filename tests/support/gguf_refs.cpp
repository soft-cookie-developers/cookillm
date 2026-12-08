#include "support/gguf_refs.hpp"

#include "io/gguf_checkpoint.hpp"
#include "io/json_file.hpp"
#include "support/host_env.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <optional>
#include <span>

namespace cookillm::testing {
namespace {

Status not_found(const std::string& what) {
  return Status(StatusCode::kNotFound, what);
}

std::optional<GgmlType> type_named(const std::string& name) {
  for (std::uint32_t id = 0; id < 64; ++id) {
    const std::optional<GgmlType> type = ggml_type_from_id(id);
    if (type && ggml_type_name(*type) == name) {
      return type;
    }
  }
  return std::nullopt;
}

} // namespace

Result<std::vector<GgufDequantRef>> load_gguf_dequant_refs() {
  const std::string gguf_path = host_env("COOKILLM_GGUF_PATH");
  const std::string ref_dir = host_env("COOKILLM_REF_DIR");
  if (gguf_path.empty() || ref_dir.empty()) {
    return not_found("COOKILLM_GGUF_PATH or COOKILLM_REF_DIR not set in host.env");
  }
  const std::filesystem::path dir = std::filesystem::path(ref_dir) / "dequant_gguf";
  if (!std::filesystem::is_directory(dir)) {
    return not_found(dir.string() + " missing; run tools/ref/make_refs.sh");
  }

  GgufCheckpoint checkpoint;
  COOKILLM_ASSIGN_OR_RETURN(checkpoint, GgufCheckpoint::open(gguf_path));

  std::vector<std::filesystem::path> manifests;
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    if (entry.path().extension() == ".json") {
      manifests.push_back(entry.path());
    }
  }
  std::sort(manifests.begin(), manifests.end());
  if (manifests.empty()) {
    return not_found(dir.string() + " holds no references; run tools/ref/make_refs.sh");
  }

  std::vector<GgufDequantRef> refs;
  for (const std::filesystem::path& manifest_path : manifests) {
    nlohmann::json manifest;
    COOKILLM_ASSIGN_OR_RETURN(manifest, read_json_file(manifest_path.string()));
    GgufDequantRef ref;
    const std::optional<GgmlType> type = type_named(manifest.at("type").get<std::string>());
    if (!type) {
      return Status(StatusCode::kParseError, manifest_path.string() + ": unknown type");
    }
    ref.type = *type;
    ref.tensor = manifest.at("tensor").get<std::string>();
    ref.cols = manifest.at("cols").get<std::int64_t>();
    ref.row_bytes = static_cast<std::int64_t>(
        ggml_row_bytes(ref.type, static_cast<std::uint64_t>(ref.cols)).value());

    const GgufCheckpointTensor tensor = checkpoint.find(ref.tensor);
    if (tensor.info == nullptr) {
      return Status(StatusCode::kNotFound, ref.tensor + " is not in " + gguf_path);
    }
    const std::span<const std::byte> data = tensor.shard->data(*tensor.info);
    for (const auto& range : manifest.at("row_ranges")) {
      const auto begin = range.at(0).get<std::int64_t>();
      const auto end = range.at(1).get<std::int64_t>();
      const auto* first =
          reinterpret_cast<const std::uint8_t*>(data.data()) + begin * ref.row_bytes;
      ref.blocks.insert(ref.blocks.end(), first, first + (end - begin) * ref.row_bytes);
    }

    std::filesystem::path npy = manifest_path;
    npy.replace_extension(".npy");
    COOKILLM_ASSIGN_OR_RETURN(ref.values, read_npy_f32(npy.string()));
    if (ref.values.shape.size() != 2 || ref.values.shape[1] != ref.cols ||
        static_cast<std::int64_t>(ref.blocks.size()) != ref.values.shape[0] * ref.row_bytes) {
      return Status(StatusCode::kParseError, npy.string() + " does not match its manifest");
    }
    refs.push_back(std::move(ref));
  }
  return refs;
}

} // namespace cookillm::testing
