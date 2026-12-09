#include "support/mmvq_refs.hpp"

#include "io/gguf_checkpoint.hpp"
#include "io/json_file.hpp"
#include "support/host_env.hpp"

#include <algorithm>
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

// Appends `count` rows of `row_bytes` from `first_row` of the tensor's data.
Status append_rows(const GgufCheckpoint& checkpoint, const std::string& name,
                   std::int64_t first_row, std::int64_t count, std::int64_t row_bytes,
                   std::vector<std::uint8_t>& bytes) {
  const GgufCheckpointTensor tensor = checkpoint.find(name);
  if (tensor.info == nullptr) {
    return not_found(name + " is not in the checkpoint");
  }
  const std::span<const std::byte> data = tensor.shard->data(*tensor.info);
  if (static_cast<std::int64_t>(data.size()) < (first_row + count) * row_bytes) {
    return Status(StatusCode::kParseError, name + " is shorter than its reference says");
  }
  const auto* first = reinterpret_cast<const std::uint8_t*>(data.data()) + first_row * row_bytes;
  bytes.insert(bytes.end(), first, first + count * row_bytes);
  return Status::ok();
}

Result<MmvqCase> read_case(const std::filesystem::path& stem, std::int64_t n_in,
                           std::int64_t tokens) {
  MmvqCase c;
  c.n_in = n_in;
  c.tokens = tokens;
  COOKILLM_ASSIGN_OR_RETURN(c.x, read_npy_f32(stem.string() + ".x.npy"));
  COOKILLM_ASSIGN_OR_RETURN(c.out, read_npy_f32(stem.string() + ".out.npy"));
  return c;
}

} // namespace

Result<std::vector<MmvqRef>> load_mmvq_refs() {
  const std::string gguf_path = host_env("COOKILLM_GGUF_PATH");
  const std::string ref_dir = host_env("COOKILLM_REF_DIR");
  if (gguf_path.empty() || ref_dir.empty()) {
    return not_found("COOKILLM_GGUF_PATH or COOKILLM_REF_DIR not set in host.env");
  }
  const std::filesystem::path dir = std::filesystem::path(ref_dir) / "mmvq_llamacpp";
  if (!std::filesystem::is_directory(dir)) {
    return not_found(dir.string() + " missing; run tools/ref/make_mmvq_refs.sh");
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
    return not_found(dir.string() + " holds no references; run tools/ref/make_mmvq_refs.sh");
  }

  std::vector<MmvqRef> refs;
  for (const std::filesystem::path& manifest_path : manifests) {
    nlohmann::json manifest;
    COOKILLM_ASSIGN_OR_RETURN(manifest, read_json_file(manifest_path.string()));
    MmvqRef ref;
    const std::string type_name = manifest.at("type").get<std::string>();
    const std::optional<GgmlType> type = type_named(type_name);
    if (!type) {
      return Status(StatusCode::kParseError, manifest_path.string() + ": unknown type");
    }
    ref.type = *type;
    const std::string stem = manifest.at("stem").get<std::string>();
    ref.tensor = manifest.at("tensor").get<std::string>();
    ref.cols = manifest.at("cols").get<std::int64_t>();
    ref.rows = manifest.at("rows").get<std::int64_t>();
    ref.row_bytes = static_cast<std::int64_t>(
        ggml_row_bytes(ref.type, static_cast<std::uint64_t>(ref.cols)).value());
    COOKILLM_RETURN_IF_ERROR(
        append_rows(checkpoint, ref.tensor, 0, ref.rows, ref.row_bytes, ref.weights));
    COOKILLM_RETURN_IF_ERROR(
        append_rows(checkpoint, ref.tensor, ref.rows, ref.rows, ref.row_bytes, ref.up_weights));
    for (const auto& n : manifest.at("plain_cols")) {
      const auto cols = n.get<std::int64_t>();
      MmvqCase c;
      COOKILLM_ASSIGN_OR_RETURN(
          c, read_case(dir / (stem + ".plain.n" + std::to_string(cols)), 1, cols));
      ref.plain.push_back(std::move(c));
      MmvqCase g;
      COOKILLM_ASSIGN_OR_RETURN(g,
                                read_case(dir / (stem + ".glu.n" + std::to_string(cols)), 1, cols));
      ref.glu.push_back(std::move(g));
    }

    if (manifest.contains("experts")) {
      const nlohmann::json& e = manifest.at("experts");
      ref.expert_tensor = e.at("tensor").get<std::string>();
      ref.expert_cols = e.at("cols").get<std::int64_t>();
      ref.expert_row_bytes = static_cast<std::int64_t>(
          ggml_row_bytes(ref.type, static_cast<std::uint64_t>(ref.expert_cols)).value());
      ref.expert_rows = e.at("rows").get<std::int64_t>();
      ref.slots = e.at("slots").get<std::int64_t>();
      const auto rows_per_expert = e.at("rows_per_expert").get<std::int64_t>();
      for (const auto& expert : e.at("experts")) {
        const std::int64_t first_row = expert.get<std::int64_t>() * rows_per_expert;
        COOKILLM_RETURN_IF_ERROR(append_rows(checkpoint, ref.expert_tensor, first_row,
                                             ref.expert_rows, ref.expert_row_bytes,
                                             ref.expert_weights));
        COOKILLM_RETURN_IF_ERROR(append_rows(checkpoint, ref.expert_tensor,
                                             first_row + ref.expert_rows, ref.expert_rows,
                                             ref.expert_row_bytes, ref.expert_up_weights));
        ++ref.experts;
      }
      for (const auto& c_json : e.at("cases")) {
        const auto n_in = c_json.at("in").get<std::int64_t>();
        const auto tokens = c_json.at("tokens").get<std::int64_t>();
        MmvqCase c;
        COOKILLM_ASSIGN_OR_RETURN(c, read_case(dir / (stem + ".experts.in" + std::to_string(n_in) +
                                                      ".t" + std::to_string(tokens)),
                                               n_in, tokens));
        c.ids = c_json.at("ids").get<std::vector<std::int32_t>>();
        MmvqCase g;
        COOKILLM_ASSIGN_OR_RETURN(g,
                                  read_case(dir / (stem + ".experts_glu.in" + std::to_string(n_in) +
                                                   ".t" + std::to_string(tokens)),
                                            n_in, tokens));
        g.ids = c.ids;
        ref.expert_cases.push_back(std::move(c));
        ref.expert_glu_cases.push_back(std::move(g));
      }
    }
    refs.push_back(std::move(ref));
  }
  return refs;
}

} // namespace cookillm::testing
