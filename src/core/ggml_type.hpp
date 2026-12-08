#pragma once

// Tensor types as GGUF files store them, with ggml's numeric ids. Quantized types pack a fixed
// number of elements (the block) into a fixed number of bytes; plain types have a block of one.
// Ids and sizes follow ggml.h and ggml.c in llama.cpp; ids that ggml has retired are absent.

#include <cstdint>
#include <optional>
#include <string_view>

namespace cookillm {

enum class GgmlType : std::uint32_t {
  kF32 = 0,
  kF16 = 1,
  kQ4_0 = 2,
  kQ4_1 = 3,
  kQ5_0 = 6,
  kQ5_1 = 7,
  kQ8_0 = 8,
  kQ8_1 = 9,
  kQ2_K = 10,
  kQ3_K = 11,
  kQ4_K = 12,
  kQ5_K = 13,
  kQ6_K = 14,
  kQ8_K = 15,
  kIQ2_XXS = 16,
  kIQ2_XS = 17,
  kIQ3_XXS = 18,
  kIQ1_S = 19,
  kIQ4_NL = 20,
  kIQ3_S = 21,
  kIQ2_S = 22,
  kIQ4_XS = 23,
  kI8 = 24,
  kI16 = 25,
  kI32 = 26,
  kI64 = 27,
  kF64 = 28,
  kIQ1_M = 29,
  kBF16 = 30,
  kTQ1_0 = 34,
  kTQ2_0 = 35,
  kMXFP4 = 39,
  kNVFP4 = 40,
  kQ1_0 = 41,
  kQ2_0 = 42,
  kF8_E4M3 = 43,
};

// The type with ggml id `id`, or nullopt for an id ggml does not define (or has retired).
std::optional<GgmlType> ggml_type_from_id(std::uint32_t id);

// ggml's spelling in upper case, as gguf-py names it, for example "IQ3_XXS".
std::string_view ggml_type_name(GgmlType type);

// Elements per block.
std::uint32_t ggml_block_size(GgmlType type);

// Bytes per block.
std::uint32_t ggml_type_size(GgmlType type);

// Bytes of a row of `elements` elements, or nullopt when `elements` is not a whole number of
// blocks or the byte count overflows 64 bits.
std::optional<std::uint64_t> ggml_row_bytes(GgmlType type, std::uint64_t elements);

} // namespace cookillm
