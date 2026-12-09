#include "support/kernel_refs.hpp"

#include "support/host_env.hpp"

#include <algorithm>
#include <span>

namespace cookillm::testing {
namespace {

Status not_found(const std::string& what) {
  return Status(StatusCode::kNotFound, what);
}

} // namespace

std::optional<GgmlType> type_named(const std::string& name) {
  for (std::uint32_t id = 0; id < 64; ++id) {
    const std::optional<GgmlType> type = ggml_type_from_id(id);
    if (type && ggml_type_name(*type) == name) {
      return type;
    }
  }
  return std::nullopt;
}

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

Result<ProductCase> read_case(const std::filesystem::path& stem, std::int64_t n_in,
                              std::int64_t tokens) {
  return read_case(stem, stem, n_in, tokens);
}

Result<ProductCase> read_case(const std::filesystem::path& stem,
                              const std::filesystem::path& out_stem, std::int64_t n_in,
                              std::int64_t tokens) {
  ProductCase c;
  c.n_in = n_in;
  c.tokens = tokens;
  COOKILLM_ASSIGN_OR_RETURN(c.x, read_npy_f32(stem.string() + ".x.npy"));
  COOKILLM_ASSIGN_OR_RETURN(c.out, read_npy_f32(out_stem.string() + ".out.npy"));
  return c;
}

Result<RefDir> open_ref_dir(const std::string& name, const std::string& script) {
  const std::string gguf_path = host_env("COOKILLM_GGUF_PATH");
  const std::string ref_dir = host_env("COOKILLM_REF_DIR");
  if (gguf_path.empty() || ref_dir.empty()) {
    return not_found("COOKILLM_GGUF_PATH or COOKILLM_REF_DIR not set in host.env");
  }
  RefDir r;
  r.dir = std::filesystem::path(ref_dir) / name;
  if (!std::filesystem::is_directory(r.dir)) {
    return not_found(r.dir.string() + " missing; run " + script);
  }
  for (const auto& entry : std::filesystem::directory_iterator(r.dir)) {
    if (entry.path().extension() == ".json") {
      r.manifests.push_back(entry.path());
    }
  }
  std::sort(r.manifests.begin(), r.manifests.end());
  if (r.manifests.empty()) {
    return not_found(r.dir.string() + " holds no references; run " + script);
  }
  COOKILLM_ASSIGN_OR_RETURN(r.checkpoint, GgufCheckpoint::open(gguf_path));
  return r;
}

} // namespace cookillm::testing
