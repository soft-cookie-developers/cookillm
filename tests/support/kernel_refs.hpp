#pragma once

// What the references of llama.cpp's own CUDA kernels (mmvq_refs, mmq_refs) share: one product's
// activations and result, and reading their files and the checkpoint rows they name.

#include "core/ggml_type.hpp"
#include "core/status.hpp"
#include "io/gguf_checkpoint.hpp"
#include "support/npy.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace cookillm::testing {

// One product: the float activations llama.cpp was given and its result.
struct ProductCase {
  std::int64_t n_in = 1;         // activation rows per token (expert products only)
  std::int64_t tokens = 1;       // activation columns, or tokens of an expert product
  std::vector<std::int32_t> ids; // [tokens, slots], expert products only
  NpyF32 x;                      // [tokens, cols] or [tokens, n_in, cols]
  NpyF32 out;                    // [tokens, rows] or [tokens, slots, rows]
};

// The block type a reference manifest names, as ggml_type_name spells it.
std::optional<GgmlType> type_named(const std::string& name);

// Appends `count` rows of `row_bytes` from `first_row` of the checkpoint tensor `name`.
Status append_rows(const GgufCheckpoint& checkpoint, const std::string& name,
                   std::int64_t first_row, std::int64_t count, std::int64_t row_bytes,
                   std::vector<std::uint8_t>& bytes);

// The case in <stem>.x.npy and <stem>.out.npy, or with `out_stem` its result in <out_stem>.out.npy
// (a case that reuses the activations of another).
Result<ProductCase> read_case(const std::filesystem::path& stem, std::int64_t n_in,
                              std::int64_t tokens);
Result<ProductCase> read_case(const std::filesystem::path& stem,
                              const std::filesystem::path& out_stem, std::int64_t n_in,
                              std::int64_t tokens);

// The .json manifests in the reference directory `name` under COOKILLM_REF_DIR, sorted, and the
// checkpoint at COOKILLM_GGUF_PATH. kNotFound names what is missing and the `script` that writes
// the references.
struct RefDir {
  std::filesystem::path dir;
  std::vector<std::filesystem::path> manifests;
  GgufCheckpoint checkpoint;
};
Result<RefDir> open_ref_dir(const std::string& name, const std::string& script);

} // namespace cookillm::testing
