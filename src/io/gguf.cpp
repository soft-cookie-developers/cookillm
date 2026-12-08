#include "io/gguf.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <limits>
#include <set>
#include <type_traits>
#include <utility>

namespace cookillm {
namespace {

static_assert(std::endian::native == std::endian::little,
              "GGUF files are read as little-endian; big-endian hosts are not supported");

constexpr std::array<std::byte, 4> kMagic = {std::byte{'G'}, std::byte{'G'}, std::byte{'U'},
                                             std::byte{'F'}};
constexpr std::uint32_t kOldestVersion = 2;
constexpr std::uint32_t kNewestVersion = 3;
constexpr std::uint32_t kLastValueTypeId = 12;

constexpr std::array<std::string_view, kLastValueTypeId + 1> kValueTypeNames = {
    "UINT8", "INT8",   "UINT16", "INT16",  "UINT32", "INT32",  "FLOAT32",
    "BOOL",  "STRING", "ARRAY",  "UINT64", "INT64",  "FLOAT64"};

// Bytes of one encoded scalar of a fixed-size type; 0 for strings and arrays.
std::size_t fixed_size(GgufValueType type) {
  switch (type) {
  case GgufValueType::kU8:
  case GgufValueType::kI8:
  case GgufValueType::kBool:
    return 1;
  case GgufValueType::kU16:
  case GgufValueType::kI16:
    return 2;
  case GgufValueType::kU32:
  case GgufValueType::kI32:
  case GgufValueType::kF32:
    return 4;
  case GgufValueType::kU64:
  case GgufValueType::kI64:
  case GgufValueType::kF64:
    return 8;
  case GgufValueType::kString:
  case GgufValueType::kArray:
    return 0;
  }
  return 0;
}

Status parse_error(const std::string& what) {
  return Status(StatusCode::kParseError, what);
}

// Sequential little-endian reads over the mapped bytes. Every read is bounds-checked, and an error
// names the byte offset where the failing read began.
class ByteReader {
public:
  explicit ByteReader(std::span<const std::byte> bytes) : bytes_(bytes) {}

  std::uint64_t offset() const { return offset_; }
  std::uint64_t remaining() const { return bytes_.size() - offset_; }

  // The bytes from `begin` up to the current offset.
  std::span<const std::byte> since(std::uint64_t begin) const {
    return bytes_.subspan(begin, offset_ - begin);
  }

  Result<std::span<const std::byte>> take(std::uint64_t n, std::string_view what) {
    if (n > remaining()) {
      return error(std::string(what) + " needs " + std::to_string(n) + " bytes but " +
                   std::to_string(remaining()) + " remain");
    }
    const std::span<const std::byte> out = bytes_.subspan(offset_, n);
    offset_ += n;
    return out;
  }

  template <typename T> Result<T> read(std::string_view what) {
    static_assert(std::is_trivially_copyable_v<T>);
    std::span<const std::byte> raw;
    COOKILLM_ASSIGN_OR_RETURN(raw, take(sizeof(T), what));
    T value;
    std::memcpy(&value, raw.data(), sizeof(T));
    return value;
  }

  // A 64-bit length, then that many bytes.
  Result<std::string_view> read_string(std::string_view what) {
    std::uint64_t length = 0;
    COOKILLM_ASSIGN_OR_RETURN(length, read<std::uint64_t>(std::string(what) + " length"));
    std::span<const std::byte> raw;
    COOKILLM_ASSIGN_OR_RETURN(raw, take(length, what));
    return std::string_view(reinterpret_cast<const char*>(raw.data()), raw.size());
  }

  Status error(const std::string& what) const {
    return parse_error("at byte " + std::to_string(offset_) + ": " + what);
  }

private:
  std::span<const std::byte> bytes_;
  std::uint64_t offset_ = 0;
};

Result<GgufValueType> read_value_type(ByteReader& reader, std::string_view what) {
  const std::uint64_t at = reader.offset();
  std::uint32_t id = 0;
  COOKILLM_ASSIGN_OR_RETURN(id, reader.read<std::uint32_t>(what));
  if (id > kLastValueTypeId) {
    return parse_error("at byte " + std::to_string(at) + ": " + std::string(what) + " " +
                       std::to_string(id) + " is not a GGUF value type");
  }
  return static_cast<GgufValueType>(id);
}

bool is_bool_byte(std::byte b) {
  return std::to_integer<std::uint8_t>(b) <= 1;
}

Result<GgufArray> read_array(ByteReader& reader) {
  GgufArray array;
  COOKILLM_ASSIGN_OR_RETURN(array.element_type, read_value_type(reader, "array element type"));
  if (array.element_type == GgufValueType::kArray) {
    return reader.error("arrays of arrays are not supported");
  }
  COOKILLM_ASSIGN_OR_RETURN(array.count, reader.read<std::uint64_t>("array count"));
  const std::uint64_t begin = reader.offset();

  const std::size_t size = fixed_size(array.element_type);
  if (size != 0) {
    if (array.count > reader.remaining() / size) {
      return reader.error("array of " + std::to_string(array.count) + " " +
                          std::string(gguf_value_type_name(array.element_type)) +
                          " runs past the end of the file");
    }
    COOKILLM_ASSIGN_OR_RETURN(array.elements, reader.take(array.count * size, "array elements"));
    if (array.element_type == GgufValueType::kBool &&
        !std::all_of(array.elements.begin(), array.elements.end(), is_bool_byte)) {
      return parse_error("bool array at byte " + std::to_string(begin) +
                         " holds a byte that is not 0 or 1");
    }
    return array;
  }

  // Strings are length-prefixed, so walk them to find where the array ends. The count is never
  // used to reserve memory; a wrong count runs out of bytes instead.
  for (std::uint64_t i = 0; i < array.count; ++i) {
    COOKILLM_RETURN_IF_ERROR(reader.read_string("array string").status());
  }
  array.elements = reader.since(begin);
  return array;
}

template <typename T> Result<GgufValue> read_scalar(ByteReader& reader) {
  T value{};
  COOKILLM_ASSIGN_OR_RETURN(value, reader.read<T>("value"));
  return GgufValue(std::in_place_type<T>, value);
}

Result<GgufValue> read_value(ByteReader& reader, GgufValueType type) {
  switch (type) {
  case GgufValueType::kU8:
    return read_scalar<std::uint8_t>(reader);
  case GgufValueType::kI8:
    return read_scalar<std::int8_t>(reader);
  case GgufValueType::kU16:
    return read_scalar<std::uint16_t>(reader);
  case GgufValueType::kI16:
    return read_scalar<std::int16_t>(reader);
  case GgufValueType::kU32:
    return read_scalar<std::uint32_t>(reader);
  case GgufValueType::kI32:
    return read_scalar<std::int32_t>(reader);
  case GgufValueType::kF32:
    return read_scalar<float>(reader);
  case GgufValueType::kBool: {
    const std::uint64_t at = reader.offset();
    std::uint8_t raw = 0;
    COOKILLM_ASSIGN_OR_RETURN(raw, reader.read<std::uint8_t>("bool value"));
    if (raw > 1) {
      return parse_error("at byte " + std::to_string(at) + ": bool value is " +
                         std::to_string(raw) + ", not 0 or 1");
    }
    return GgufValue(std::in_place_type<bool>, raw == 1);
  }
  case GgufValueType::kString: {
    std::string_view text;
    COOKILLM_ASSIGN_OR_RETURN(text, reader.read_string("string value"));
    return GgufValue(std::in_place_type<std::string_view>, text);
  }
  case GgufValueType::kArray: {
    GgufArray array;
    COOKILLM_ASSIGN_OR_RETURN(array, read_array(reader));
    return GgufValue(std::in_place_type<GgufArray>, array);
  }
  case GgufValueType::kU64:
    return read_scalar<std::uint64_t>(reader);
  case GgufValueType::kI64:
    return read_scalar<std::int64_t>(reader);
  case GgufValueType::kF64:
    return read_scalar<double>(reader);
  }
  return reader.error("unhandled value type");
}

Result<GgufKeyValue> read_key_value(ByteReader& reader) {
  GgufKeyValue kv;
  std::string_view key;
  COOKILLM_ASSIGN_OR_RETURN(key, reader.read_string("key"));
  if (key.empty()) {
    return reader.error("empty key");
  }
  if (key.find('\0') != std::string_view::npos) {
    return reader.error("key contains a NUL byte");
  }
  kv.key = std::string(key);
  GgufValueType type = GgufValueType::kU8;
  COOKILLM_ASSIGN_OR_RETURN(type, read_value_type(reader, "value type"));
  const std::uint64_t begin = reader.offset();
  Result<GgufValue> value = read_value(reader, type);
  if (!value.is_ok()) {
    return value.status().with_context("key " + kv.key);
  }
  kv.value = std::move(value).value();
  kv.encoding = reader.since(begin);
  return kv;
}

Result<std::uint32_t> read_alignment(const std::vector<GgufKeyValue>& metadata) {
  for (const GgufKeyValue& kv : metadata) {
    if (kv.key != "general.alignment") {
      continue;
    }
    const auto* value = std::get_if<std::uint32_t>(&kv.value);
    if (value == nullptr) {
      return parse_error("general.alignment is " +
                         std::string(gguf_value_type_name(gguf_value_type(kv.value))) +
                         ", not UINT32");
    }
    if (*value == 0 || !std::has_single_bit(*value)) {
      return parse_error("general.alignment " + std::to_string(*value) + " is not a power of two");
    }
    return *value;
  }
  return GgufFile::kDefaultAlignment;
}

// Reads one tensor descriptor and checks it on its own: name, rank, extents, type and size.
Result<GgufTensorInfo> read_tensor_info(ByteReader& reader) {
  GgufTensorInfo info;
  std::string_view name;
  COOKILLM_ASSIGN_OR_RETURN(name, reader.read_string("tensor name"));
  if (name.empty()) {
    return reader.error("empty tensor name");
  }
  if (name.find('\0') != std::string_view::npos) {
    return reader.error("tensor name contains a NUL byte");
  }
  if (name.size() > GgufFile::kMaxTensorName) {
    return reader.error("tensor name " + std::string(name) + " is longer than " +
                        std::to_string(GgufFile::kMaxTensorName) + " bytes");
  }
  info.name = std::string(name);

  const auto fail = [&info](const std::string& what) {
    return parse_error("tensor " + info.name + ": " + what);
  };

  std::uint32_t n_dims = 0;
  COOKILLM_ASSIGN_OR_RETURN(n_dims, reader.read<std::uint32_t>("tensor rank"));
  if (n_dims > GgufFile::kMaxDims) {
    return fail("rank " + std::to_string(n_dims) + " exceeds " +
                std::to_string(GgufFile::kMaxDims));
  }
  std::uint64_t elements = 1;
  for (std::uint32_t i = 0; i < n_dims; ++i) {
    std::uint64_t extent = 0;
    COOKILLM_ASSIGN_OR_RETURN(extent, reader.read<std::uint64_t>("tensor extent"));
    // ggml keeps extents as int64_t.
    if (extent > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
      return fail("extent " + std::to_string(extent) + " is negative as int64");
    }
    if (__builtin_mul_overflow(elements, extent, &elements) ||
        elements > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
      return fail("element count overflows int64");
    }
    info.dims.push_back(extent);
  }

  std::uint32_t type_id = 0;
  COOKILLM_ASSIGN_OR_RETURN(type_id, reader.read<std::uint32_t>("tensor type"));
  const std::optional<GgmlType> type = ggml_type_from_id(type_id);
  if (!type) {
    return fail("type id " + std::to_string(type_id) + " is not a ggml type");
  }
  info.type = *type;

  const std::uint64_t ne0 = info.dims.empty() ? 1 : info.dims[0];
  const std::optional<std::uint64_t> row_bytes = ggml_row_bytes(info.type, ne0);
  if (!row_bytes) {
    return fail("ne0 " + std::to_string(ne0) + " is not a multiple of the " +
                std::string(ggml_type_name(info.type)) + " block of " +
                std::to_string(ggml_block_size(info.type)));
  }
  const std::uint64_t rows = ne0 == 0 ? 0 : elements / ne0;
  if (__builtin_mul_overflow(*row_bytes, rows, &info.nbytes)) {
    return fail("byte size overflows 64 bits");
  }

  COOKILLM_ASSIGN_OR_RETURN(info.offset, reader.read<std::uint64_t>("tensor offset"));
  return info;
}

std::uint64_t pad_to(std::uint64_t value, std::uint64_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

// As gguf.cpp requires: in descriptor order, each tensor starts where the previous one ended,
// padded to the alignment, and every tensor ends inside the file.
Status check_layout(const std::vector<GgufTensorInfo>& in_file_order, std::uint64_t alignment,
                    std::uint64_t data_offset, std::uint64_t file_size) {
  const std::uint64_t data_size = file_size - data_offset;
  std::uint64_t cursor = 0;
  for (const GgufTensorInfo& info : in_file_order) {
    if (info.offset != cursor) {
      return parse_error("tensor " + info.name + " is at data offset " +
                         std::to_string(info.offset) + " but the layout puts it at " +
                         std::to_string(cursor));
    }
    if (info.offset > data_size || info.nbytes > data_size - info.offset) {
      return parse_error("tensor " + info.name + " ends at data offset " +
                         std::to_string(info.offset + info.nbytes) + " past the data section of " +
                         std::to_string(data_size) + " bytes");
    }
    cursor = pad_to(info.offset + info.nbytes, alignment);
  }
  return Status::ok();
}

} // namespace

std::string_view gguf_value_type_name(GgufValueType type) {
  return kValueTypeNames[static_cast<std::size_t>(type)];
}

GgufValueType gguf_value_type(const GgufValue& value) {
  return static_cast<GgufValueType>(value.index());
}

std::uint64_t GgufTensorInfo::elements() const {
  std::uint64_t count = 1;
  for (const std::uint64_t extent : dims) {
    count *= extent;
  }
  return count;
}

Result<GgufFile> GgufFile::open(const std::string& path) {
  GgufFile result;
  COOKILLM_ASSIGN_OR_RETURN(result.file_, MappedFile::open(path));
  const auto with_path = [&path](const Status& status) { return status.with_context(path); };
  ByteReader reader(result.file_.bytes());

  Result<std::span<const std::byte>> magic = reader.take(kMagic.size(), "magic");
  if (!magic.is_ok()) {
    return with_path(magic.status());
  }
  if (!std::equal(magic.value().begin(), magic.value().end(), kMagic.begin())) {
    return with_path(parse_error("missing the GGUF magic"));
  }

  Result<std::uint32_t> version = reader.read<std::uint32_t>("version");
  if (!version.is_ok()) {
    return with_path(version.status());
  }
  result.version_ = version.value();
  if ((result.version_ & 0xFFFFu) == 0) {
    return with_path(parse_error("version " + std::to_string(result.version_) +
                                 " reads as byte-swapped; the file is big-endian"));
  }
  if (result.version_ < kOldestVersion || result.version_ > kNewestVersion) {
    return with_path(parse_error("version " + std::to_string(result.version_) +
                                 " is not supported (2 and 3 are)"));
  }

  Result<std::uint64_t> n_tensors = reader.read<std::uint64_t>("tensor count");
  if (!n_tensors.is_ok()) {
    return with_path(n_tensors.status());
  }
  Result<std::uint64_t> n_kv = reader.read<std::uint64_t>("metadata count");
  if (!n_kv.is_ok()) {
    return with_path(n_kv.status());
  }

  // Counts are not trusted for reservations: a wrong count runs out of bytes instead.
  std::set<std::string, std::less<>> keys;
  for (std::uint64_t i = 0; i < n_kv.value(); ++i) {
    Result<GgufKeyValue> kv = read_key_value(reader);
    if (!kv.is_ok()) {
      return with_path(kv.status());
    }
    if (!keys.insert(kv.value().key).second) {
      return with_path(parse_error("duplicate key " + kv.value().key));
    }
    result.metadata_.push_back(std::move(kv).value());
  }

  Result<std::uint32_t> alignment = read_alignment(result.metadata_);
  if (!alignment.is_ok()) {
    return with_path(alignment.status());
  }
  result.alignment_ = alignment.value();

  std::set<std::string, std::less<>> names;
  for (std::uint64_t i = 0; i < n_tensors.value(); ++i) {
    Result<GgufTensorInfo> info = read_tensor_info(reader);
    if (!info.is_ok()) {
      return with_path(info.status());
    }
    if (!names.insert(info.value().name).second) {
      return with_path(parse_error("duplicate tensor name " + info.value().name));
    }
    result.tensors_.push_back(std::move(info).value());
  }

  // The data section starts at the next multiple of the alignment, which may lie past the end of
  // a file with no tensors.
  result.data_offset_ = pad_to(reader.offset(), result.alignment_);
  if (!result.tensors_.empty() && result.data_offset_ > result.file_.size()) {
    return with_path(parse_error("data section would start at byte " +
                                 std::to_string(result.data_offset_) +
                                 ", past the end of the file"));
  }
  if (!result.tensors_.empty()) {
    const Status layout =
        check_layout(result.tensors_, result.alignment_, result.data_offset_, result.file_.size());
    if (!layout.is_ok()) {
      return with_path(layout);
    }
  }

  std::sort(result.tensors_.begin(), result.tensors_.end(),
            [](const GgufTensorInfo& a, const GgufTensorInfo& b) { return a.name < b.name; });
  return result;
}

const GgufKeyValue* GgufFile::find_metadata(std::string_view key) const {
  for (const GgufKeyValue& kv : metadata_) {
    if (kv.key == key) {
      return &kv;
    }
  }
  return nullptr;
}

Result<std::uint64_t> GgufFile::metadata_uint(std::string_view key) const {
  const GgufKeyValue* kv = find_metadata(key);
  if (kv == nullptr) {
    return Status(StatusCode::kNotFound, path() + ": no metadata key " + std::string(key));
  }
  return std::visit(
      [&](const auto& value) -> Result<std::uint64_t> {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
          if constexpr (std::is_signed_v<T>) {
            if (value < 0) {
              return parse_error(path() + ": " + std::string(key) + " is negative");
            }
          }
          return static_cast<std::uint64_t>(value);
        } else {
          return parse_error(path() + ": " + std::string(key) + " is " +
                             std::string(gguf_value_type_name(gguf_value_type(kv->value))) +
                             ", not an integer");
        }
      },
      kv->value);
}

const GgufTensorInfo* GgufFile::find(const std::string& name) const {
  const auto it = std::lower_bound(
      tensors_.begin(), tensors_.end(), name,
      [](const GgufTensorInfo& info, const std::string& key) { return info.name < key; });
  if (it == tensors_.end() || it->name != name) {
    return nullptr;
  }
  return &*it;
}

std::span<const std::byte> GgufFile::data(const GgufTensorInfo& info) const {
  return file_.bytes().subspan(data_offset_ + info.offset, info.nbytes);
}

} // namespace cookillm
