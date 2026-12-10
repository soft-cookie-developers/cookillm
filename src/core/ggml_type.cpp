#include "core/ggml_type.hpp"

#include <array>

namespace cookillm {
namespace {

struct GgmlTypeEntry {
  GgmlType type;
  std::string_view name;
  std::uint32_t block_size;
  std::uint32_t type_size;
};

constexpr std::array<GgmlTypeEntry, 36> kGgmlTypes = {{
    {GgmlType::kF32, "F32", 1, 4},
    {GgmlType::kF16, "F16", 1, 2},
    {GgmlType::kQ4_0, "Q4_0", 32, 18},
    {GgmlType::kQ4_1, "Q4_1", 32, 20},
    {GgmlType::kQ5_0, "Q5_0", 32, 22},
    {GgmlType::kQ5_1, "Q5_1", 32, 24},
    {GgmlType::kQ8_0, "Q8_0", 32, 34},
    {GgmlType::kQ8_1, "Q8_1", 32, 36},
    {GgmlType::kQ2_K, "Q2_K", 256, 84},
    {GgmlType::kQ3_K, "Q3_K", 256, 110},
    {GgmlType::kQ4_K, "Q4_K", 256, 144},
    {GgmlType::kQ5_K, "Q5_K", 256, 176},
    {GgmlType::kQ6_K, "Q6_K", 256, 210},
    {GgmlType::kQ8_K, "Q8_K", 256, 292},
    {GgmlType::kIQ2_XXS, "IQ2_XXS", 256, 66},
    {GgmlType::kIQ2_XS, "IQ2_XS", 256, 74},
    {GgmlType::kIQ3_XXS, "IQ3_XXS", 256, 98},
    {GgmlType::kIQ1_S, "IQ1_S", 256, 50},
    {GgmlType::kIQ4_NL, "IQ4_NL", 32, 18},
    {GgmlType::kIQ3_S, "IQ3_S", 256, 110},
    {GgmlType::kIQ2_S, "IQ2_S", 256, 82},
    {GgmlType::kIQ4_XS, "IQ4_XS", 256, 136},
    {GgmlType::kI8, "I8", 1, 1},
    {GgmlType::kI16, "I16", 1, 2},
    {GgmlType::kI32, "I32", 1, 4},
    {GgmlType::kI64, "I64", 1, 8},
    {GgmlType::kF64, "F64", 1, 8},
    {GgmlType::kIQ1_M, "IQ1_M", 256, 56},
    {GgmlType::kBF16, "BF16", 1, 2},
    {GgmlType::kTQ1_0, "TQ1_0", 256, 54},
    {GgmlType::kTQ2_0, "TQ2_0", 256, 66},
    {GgmlType::kMXFP4, "MXFP4", 32, 17},
    {GgmlType::kNVFP4, "NVFP4", 64, 36},
    {GgmlType::kQ1_0, "Q1_0", 128, 18},
    {GgmlType::kQ2_0, "Q2_0", 64, 18},
    {GgmlType::kF8_E4M3, "F8_E4M3", 1, 1},
}};

// Ids are sparse, so lookups scan the table; it is short and only the loader calls this.
const GgmlTypeEntry* find_entry(std::uint32_t id) {
  for (const GgmlTypeEntry& e : kGgmlTypes) {
    if (static_cast<std::uint32_t>(e.type) == id) {
      return &e;
    }
  }
  return nullptr;
}

const GgmlTypeEntry& entry(GgmlType type) {
  return *find_entry(static_cast<std::uint32_t>(type));
}

constexpr bool ids_ascend() {
  for (std::size_t i = 1; i < kGgmlTypes.size(); ++i) {
    if (kGgmlTypes[i - 1].type >= kGgmlTypes[i].type) {
      return false;
    }
  }
  return true;
}
static_assert(ids_ascend(), "kGgmlTypes must list each GgmlType once, in id order");

} // namespace

std::optional<GgmlType> ggml_type_from_id(std::uint32_t id) {
  const GgmlTypeEntry* e = find_entry(id);
  if (e == nullptr) {
    return std::nullopt;
  }
  return e->type;
}

std::string_view ggml_type_name(GgmlType type) {
  return entry(type).name;
}

std::uint32_t ggml_block_size(GgmlType type) {
  return entry(type).block_size;
}

std::uint32_t ggml_type_size(GgmlType type) {
  return entry(type).type_size;
}

std::optional<std::uint64_t> ggml_row_bytes(GgmlType type, std::uint64_t elements) {
  const GgmlTypeEntry& e = entry(type);
  if (elements % e.block_size != 0) {
    return std::nullopt;
  }
  std::uint64_t bytes = 0;
  if (__builtin_mul_overflow(elements / e.block_size, std::uint64_t{e.type_size}, &bytes)) {
    return std::nullopt;
  }
  return bytes;
}

} // namespace cookillm
