#pragma once

// One .safetensors file: an 8-byte little-endian header length, a JSON header naming every tensor's
// dtype, shape and byte range, then the raw data. The file is mapped, not copied; tensor data is
// handed out as spans into the mapping.

#include "core/dtype.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"
#include "io/mapped_file.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <vector>

namespace cookillm {

struct TensorInfo {
  std::string name;
  DType dtype = DType::kF32;
  Dims shape;
  // Byte range within the data section, which starts right after the header.
  std::uint64_t data_begin = 0;
  std::uint64_t data_end = 0;

  std::uint64_t nbytes() const { return data_end - data_begin; }
};

class SafetensorsFile {
public:
  // The format caps the JSON header at 100 MB.
  static constexpr std::uint64_t kMaxHeaderBytes = 100'000'000;

  // Maps `path` and validates its header: JSON object, known dtypes, non-negative extents whose
  // element count times the dtype size equals the byte range, and byte ranges that tile the data
  // section exactly (in bounds, no overlap, no gaps).
  static Result<SafetensorsFile> open(const std::string& path);

  const std::string& path() const { return file_.path(); }
  std::size_t file_size() const { return file_.size(); }
  // Length of the JSON header, excluding the 8-byte length prefix.
  std::uint64_t header_size() const { return header_size_; }
  // Offset of the data section from the start of the file.
  std::uint64_t data_offset() const { return 8 + header_size_; }

  // Every tensor, sorted by name.
  const std::vector<TensorInfo>& tensors() const { return tensors_; }

  // The optional "__metadata__" string map.
  const std::map<std::string, std::string>& metadata() const { return metadata_; }

  // nullptr when absent.
  const TensorInfo* find(const std::string& name) const;

  // The tensor's raw bytes inside the mapping. `info` must come from this file.
  std::span<const std::byte> data(const TensorInfo& info) const;

  const MappedFile& mapping() const { return file_; }

private:
  MappedFile file_;
  std::uint64_t header_size_ = 0;
  std::vector<TensorInfo> tensors_;
  std::map<std::string, std::string> metadata_;
};

} // namespace cookillm
