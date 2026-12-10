#include "support/mmvq_refs.hpp"

#include "io/gguf_checkpoint.hpp"
#include "io/json_file.hpp"

#include <filesystem>
#include <optional>

namespace cookillm::testing {

Result<std::vector<MmvqRef>> load_mmvq_refs() {
  RefDir r;
  COOKILLM_ASSIGN_OR_RETURN(r, open_ref_dir("mmvq_llamacpp", "tools/ref/make_mmvq_refs.sh"));
  const std::filesystem::path& dir = r.dir;
  const GgufCheckpoint& checkpoint = r.checkpoint;

  std::vector<MmvqRef> refs;
  for (const std::filesystem::path& manifest_path : r.manifests) {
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
      ProductCase c;
      COOKILLM_ASSIGN_OR_RETURN(
          c, read_case(dir / (stem + ".plain.n" + std::to_string(cols)), 1, cols));
      ref.plain.push_back(std::move(c));
      ProductCase g;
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
        ProductCase c;
        COOKILLM_ASSIGN_OR_RETURN(c, read_case(dir / (stem + ".experts.in" + std::to_string(n_in) +
                                                      ".t" + std::to_string(tokens)),
                                               n_in, tokens));
        c.ids = c_json.at("ids").get<std::vector<std::int32_t>>();
        ProductCase g;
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
