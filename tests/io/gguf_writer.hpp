#pragma once

// Builds small GGUF files byte by byte for tests. The defaults give a valid file; every field can
// be set to something invalid to test rejection.

#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

namespace cookillm::testing {

// GGUF value type ids, as plain numbers so tests can also write invalid ones.
namespace gguf_type {
inline constexpr std::uint32_t kU8 = 0;
inline constexpr std::uint32_t kU16 = 2;
inline constexpr std::uint32_t kU32 = 4;
inline constexpr std::uint32_t kI32 = 5;
inline constexpr std::uint32_t kF32 = 6;
inline constexpr std::uint32_t kBool = 7;
inline constexpr std::uint32_t kString = 8;
inline constexpr std::uint32_t kArray = 9;
inline constexpr std::uint32_t kU64 = 10;
inline constexpr std::uint32_t kI64 = 11;
inline constexpr std::uint32_t kF64 = 12;
} // namespace gguf_type

// Little-endian bytes of a trivially copyable value.
template <typename T> std::string le_bytes(T value) {
  static_assert(std::is_trivially_copyable_v<T>);
  std::string out(sizeof(T), '\0');
  std::memcpy(out.data(), &value, sizeof(T));
  return out;
}

// A 64-bit length, then the bytes.
std::string gguf_string(const std::string& text);

class GgufWriter {
public:
  std::string magic = "GGUF";
  std::uint32_t version = 3;
  // Data padding. A file that declares general.alignment must set this to match.
  std::uint64_t alignment = 32;

  // A metadata entry whose value encoding is given as is.
  void add_raw(const std::string& key, std::uint32_t type, const std::string& encoded);

  template <typename T> void add(const std::string& key, std::uint32_t type, T value) {
    add_raw(key, type, le_bytes(value));
  }
  void add_string(const std::string& key, const std::string& value);

  template <typename T>
  void add_array(const std::string& key, std::uint32_t element_type, const std::vector<T>& values) {
    std::string encoded = le_bytes(element_type) + le_bytes<std::uint64_t>(values.size());
    for (const T& v : values) {
      encoded += le_bytes(v);
    }
    add_raw(key, gguf_type::kArray, encoded);
  }
  void add_string_array(const std::string& key, const std::vector<std::string>& values);

  // A tensor whose data is `data`. Its descriptor offset is the natural one (data laid out back to
  // back, each start padded to the alignment) unless `offset` overrides it; the data is always
  // written at the natural place.
  void add_tensor(const std::string& name, std::uint32_t type_id, std::vector<std::uint64_t> dims,
                  const std::string& data, std::optional<std::uint64_t> offset = std::nullopt);

  // The descriptor offset add_tensor would give the next tensor.
  std::uint64_t next_offset() const;

  std::string bytes() const;

private:
  struct Tensor {
    std::string name;
    std::uint32_t type_id;
    std::vector<std::uint64_t> dims;
    std::string data;
    std::uint64_t natural_offset;
    std::uint64_t offset;
  };

  std::vector<std::string> metadata_;
  std::vector<Tensor> tensors_;
};

} // namespace cookillm::testing
