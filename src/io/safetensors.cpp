#include "io/safetensors.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <utility>

#include <nlohmann/json.hpp>

namespace cookillm {
namespace {

static_assert(std::endian::native == std::endian::little,
              "safetensors data is little-endian; big-endian hosts are not supported");

using json = nlohmann::json;

Status parse_error(const std::string& path, const std::string& what) {
  return Status(StatusCode::kParseError, path + ": " + what);
}

Result<std::uint64_t> to_u64(const json& value, const std::string& what) {
  if (value.is_number_unsigned()) {
    return value.get<std::uint64_t>();
  }
  if (value.is_number_integer() && value.get<std::int64_t>() >= 0) {
    return static_cast<std::uint64_t>(value.get<std::int64_t>());
  }
  return Status(StatusCode::kParseError, what + " must be a non-negative integer");
}

Result<TensorInfo> parse_tensor_entry(const std::string& name, const json& entry) {
  if (!entry.is_object()) {
    return Status(StatusCode::kParseError, "entry is not a JSON object");
  }
  const auto dtype_it = entry.find("dtype");
  const auto shape_it = entry.find("shape");
  const auto offsets_it = entry.find("data_offsets");
  if (dtype_it == entry.end() || shape_it == entry.end() || offsets_it == entry.end()) {
    return Status(StatusCode::kParseError, "entry needs dtype, shape and data_offsets");
  }

  TensorInfo info;
  info.name = name;

  if (!dtype_it->is_string()) {
    return Status(StatusCode::kParseError, "dtype is not a string");
  }
  const auto dtype = parse_dtype(dtype_it->get<std::string>());
  if (!dtype) {
    return Status(StatusCode::kParseError, "unsupported dtype " + dtype_it->get<std::string>());
  }
  info.dtype = *dtype;

  if (!shape_it->is_array()) {
    return Status(StatusCode::kParseError, "shape is not an array");
  }
  std::vector<std::int64_t> extents;
  for (const json& extent : *shape_it) {
    std::uint64_t value = 0;
    COOKILLM_ASSIGN_OR_RETURN(value, to_u64(extent, "shape extent"));
    if (value > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
      return Status(StatusCode::kParseError, "shape extent is too large");
    }
    extents.push_back(static_cast<std::int64_t>(value));
  }
  Result<Dims> shape = Dims::from(extents);
  if (!shape.is_ok()) {
    return Status(StatusCode::kParseError, "shape " + shape.status().message());
  }
  info.shape = shape.value();

  if (!offsets_it->is_array() || offsets_it->size() != 2) {
    return Status(StatusCode::kParseError, "data_offsets must be an array of two integers");
  }
  COOKILLM_ASSIGN_OR_RETURN(info.data_begin, to_u64((*offsets_it)[0], "data_offsets[0]"));
  COOKILLM_ASSIGN_OR_RETURN(info.data_end, to_u64((*offsets_it)[1], "data_offsets[1]"));
  if (info.data_end < info.data_begin) {
    return Status(StatusCode::kParseError, "data_offsets end before they begin");
  }

  // Element count times element size must equal the byte range, without overflowing.
  std::uint64_t expected = dtype_size(info.dtype);
  for (const std::int64_t extent : info.shape.values()) {
    if (__builtin_mul_overflow(expected, static_cast<std::uint64_t>(extent), &expected)) {
      return Status(StatusCode::kParseError, "byte size of shape overflows 64 bits");
    }
  }
  if (expected != info.nbytes()) {
    return Status(StatusCode::kParseError,
                  "shape " + info.shape.to_string() + " of " + std::string(dtype_name(info.dtype)) +
                      " needs " + std::to_string(expected) + " bytes but data_offsets span " +
                      std::to_string(info.nbytes()));
  }
  return info;
}

// The data section must be covered exactly: ranges sorted by start begin where the previous one
// ended, and the last one ends at the end of the file.
Status check_tiling(std::vector<const TensorInfo*> by_offset, std::uint64_t data_size) {
  std::sort(by_offset.begin(), by_offset.end(), [](const TensorInfo* a, const TensorInfo* b) {
    return std::pair(a->data_begin, a->data_end) < std::pair(b->data_begin, b->data_end);
  });
  std::uint64_t cursor = 0;
  for (const TensorInfo* info : by_offset) {
    if (info->data_end > data_size) {
      return Status(StatusCode::kParseError,
                    info->name + " ends at byte " + std::to_string(info->data_end) +
                        " past the data section of " + std::to_string(data_size) + " bytes");
    }
    if (info->data_begin < cursor) {
      return Status(StatusCode::kParseError, info->name +
                                                 " overlaps the tensor before it at byte " +
                                                 std::to_string(info->data_begin));
    }
    if (info->data_begin > cursor) {
      return Status(StatusCode::kParseError, "unused bytes " + std::to_string(cursor) + " to " +
                                                 std::to_string(info->data_begin) + " before " +
                                                 info->name);
    }
    cursor = info->data_end;
  }
  if (cursor != data_size) {
    return Status(StatusCode::kParseError, "data section has " + std::to_string(data_size) +
                                               " bytes but tensors cover " +
                                               std::to_string(cursor));
  }
  return Status::ok();
}

} // namespace

Result<SafetensorsFile> SafetensorsFile::open(const std::string& path) {
  SafetensorsFile result;
  COOKILLM_ASSIGN_OR_RETURN(result.file_, MappedFile::open(path));
  const std::span<const std::byte> bytes = result.file_.bytes();

  if (bytes.size() < 8) {
    return parse_error(path, "file is shorter than the 8-byte header length");
  }
  std::uint64_t header_size = 0;
  std::memcpy(&header_size, bytes.data(), sizeof(header_size));
  if (header_size > kMaxHeaderBytes) {
    return parse_error(path, "header length " + std::to_string(header_size) +
                                 " exceeds the 100 MB limit");
  }
  if (header_size > bytes.size() - 8) {
    return parse_error(path, "header length " + std::to_string(header_size) +
                                 " runs past the end of the file");
  }
  result.header_size_ = header_size;

  const auto* header_begin = reinterpret_cast<const char*>(bytes.data() + 8);
  const json header =
      json::parse(header_begin, header_begin + header_size, nullptr, /*allow_exceptions=*/false);
  if (header.is_discarded()) {
    return parse_error(path, "header is not valid JSON");
  }
  if (!header.is_object()) {
    return parse_error(path, "header is not a JSON object");
  }

  for (const auto& [key, value] : header.items()) {
    if (key == "__metadata__") {
      if (!value.is_object()) {
        return parse_error(path, "__metadata__ is not a JSON object");
      }
      for (const auto& [meta_key, meta_value] : value.items()) {
        if (!meta_value.is_string()) {
          return parse_error(path, "__metadata__ value for " + meta_key + " is not a string");
        }
        result.metadata_[meta_key] = meta_value.get<std::string>();
      }
      continue;
    }
    Result<TensorInfo> info = parse_tensor_entry(key, value);
    if (!info.is_ok()) {
      return info.status().with_context(path + ": tensor " + key);
    }
    result.tensors_.push_back(std::move(info).value());
  }

  std::sort(result.tensors_.begin(), result.tensors_.end(),
            [](const TensorInfo& a, const TensorInfo& b) { return a.name < b.name; });

  std::vector<const TensorInfo*> by_offset;
  by_offset.reserve(result.tensors_.size());
  for (const TensorInfo& info : result.tensors_) {
    by_offset.push_back(&info);
  }
  const Status tiling = check_tiling(std::move(by_offset), bytes.size() - 8 - header_size);
  if (!tiling.is_ok()) {
    return tiling.with_context(path);
  }
  return result;
}

const TensorInfo* SafetensorsFile::find(const std::string& name) const {
  const auto it = std::lower_bound(
      tensors_.begin(), tensors_.end(), name,
      [](const TensorInfo& info, const std::string& key) { return info.name < key; });
  if (it == tensors_.end() || it->name != name) {
    return nullptr;
  }
  return &*it;
}

std::span<const std::byte> SafetensorsFile::data(const TensorInfo& info) const {
  return file_.bytes().subspan(data_offset() + info.data_begin, info.nbytes());
}

} // namespace cookillm
