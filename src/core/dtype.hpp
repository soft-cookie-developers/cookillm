#pragma once

#include <cstddef>
#include <optional>
#include <string_view>

namespace cookillm {

// Element types, named as safetensors names them.
enum class DType {
  kBool,
  kU8,
  kI8,
  kI16,
  kI32,
  kI64,
  kF8E4M3,
  kF8E5M2,
  kF16,
  kBF16,
  kF32,
  kF64,
};

// Size of one element in bytes.
std::size_t dtype_size(DType dtype);

// The safetensors spelling, for example "BF16".
std::string_view dtype_name(DType dtype);

// Parses the safetensors spelling. Returns nullopt for anything this engine does not handle.
std::optional<DType> parse_dtype(std::string_view name);

} // namespace cookillm
