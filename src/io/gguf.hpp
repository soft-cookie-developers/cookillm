#pragma once

// One GGUF file: the magic "GGUF", a version, key/value metadata, tensor descriptors, then the
// tensor data at an aligned offset. The file is mapped, not copied; strings, arrays and tensor data
// are handed out as views into the mapping. The checks follow ggml/src/gguf.cpp in llama.cpp, so a
// file this accepts is one llama.cpp accepts too.

#include "core/ggml_type.hpp"
#include "core/status.hpp"
#include "io/mapped_file.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace cookillm {

// Metadata value types with their on-disk ids.
enum class GgufValueType : std::uint32_t {
  kU8 = 0,
  kI8 = 1,
  kU16 = 2,
  kI16 = 3,
  kU32 = 4,
  kI32 = 5,
  kF32 = 6,
  kBool = 7,
  kString = 8,
  kArray = 9,
  kU64 = 10,
  kI64 = 11,
  kF64 = 12,
};

// gguf-py's spelling, for example "UINT32".
std::string_view gguf_value_type_name(GgufValueType type);

// An array value. Its elements stay encoded in the mapping: fixed-size little-endian scalars, or
// for strings a 64-bit length then the bytes, one after another.
struct GgufArray {
  GgufValueType element_type = GgufValueType::kU8;
  std::uint64_t count = 0;
  std::span<const std::byte> elements;
};

// The alternatives are in value-type id order, so index() is the GgufValueType id.
using GgufValue = std::variant<std::uint8_t, std::int8_t, std::uint16_t, std::int16_t,
                               std::uint32_t, std::int32_t, float, bool, std::string_view,
                               GgufArray, std::uint64_t, std::int64_t, double>;

GgufValueType gguf_value_type(const GgufValue& value);

struct GgufKeyValue {
  std::string key;
  GgufValue value;
  // The value as stored, after its type id: the scalar, the string with its length, or the
  // array's element type, count and elements.
  std::span<const std::byte> encoding;
};

struct GgufTensorInfo {
  std::string name;
  GgmlType type = GgmlType::kF32;
  // Extents in ggml order: dims[0] (ne0) is the contiguous one. Between zero and four of them.
  std::vector<std::uint64_t> dims;
  // Byte offset within the data section.
  std::uint64_t offset = 0;
  std::uint64_t nbytes = 0;

  std::uint64_t elements() const;
};

class GgufFile {
public:
  static constexpr std::uint32_t kDefaultAlignment = 32;
  // ggml stores names in a 64-byte buffer with a terminating NUL.
  static constexpr std::size_t kMaxTensorName = 63;
  static constexpr std::size_t kMaxDims = 4;

  // Maps `path` and validates it: magic, version 2 or 3, unique non-empty keys, known value types
  // with no nested arrays, bools of 0 or 1, a power-of-two general.alignment, unique tensor names
  // that fit ggml, known tensor types, ne0 a whole number of blocks, sizes that fit 64 bits, and
  // tensor data laid out back to back in descriptor order, each start padded to the alignment and
  // each end inside the file.
  static Result<GgufFile> open(const std::string& path);

  const std::string& path() const { return file_.path(); }
  std::size_t file_size() const { return file_.size(); }
  std::uint32_t version() const { return version_; }
  std::uint32_t alignment() const { return alignment_; }
  // Offset of the data section from the start of the file.
  std::uint64_t data_offset() const { return data_offset_; }

  // Metadata in file order.
  const std::vector<GgufKeyValue>& metadata() const { return metadata_; }

  // nullptr when absent.
  const GgufKeyValue* find_metadata(std::string_view key) const;

  // An integer value of any integer type, widened. kNotFound when absent; kParseError when the
  // value is not an integer or is negative.
  Result<std::uint64_t> metadata_uint(std::string_view key) const;

  // Every tensor, sorted by name.
  const std::vector<GgufTensorInfo>& tensors() const { return tensors_; }

  // nullptr when absent.
  const GgufTensorInfo* find(const std::string& name) const;

  // The tensor's bytes inside the mapping. `info` must come from this file.
  std::span<const std::byte> data(const GgufTensorInfo& info) const;

  const MappedFile& mapping() const { return file_; }

private:
  MappedFile file_;
  std::uint32_t version_ = 0;
  std::uint32_t alignment_ = kDefaultAlignment;
  std::uint64_t data_offset_ = 0;
  std::vector<GgufKeyValue> metadata_;
  std::vector<GgufTensorInfo> tensors_;
};

} // namespace cookillm
