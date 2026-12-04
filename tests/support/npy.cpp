#include "support/npy.hpp"

#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>

namespace cookillm::testing {
namespace {

Status parse_error(const std::string& path, const std::string& what) {
  return Status(StatusCode::kParseError, path + ": " + what);
}

// The value text after `'key':` in the header dict, up to the next top-level comma or brace.
std::string header_value(const std::string& header, const std::string& key) {
  const std::size_t at = header.find("'" + key + "':");
  if (at == std::string::npos) {
    return {};
  }
  std::size_t begin = at + key.size() + 3;
  while (begin < header.size() && header[begin] == ' ') {
    ++begin;
  }
  int depth = 0;
  std::size_t end = begin;
  for (; end < header.size(); ++end) {
    const char c = header[end];
    if (c == '(') {
      ++depth;
    } else if (c == ')') {
      --depth;
    } else if ((c == ',' || c == '}') && depth == 0) {
      break;
    }
  }
  return header.substr(begin, end - begin);
}

} // namespace

Result<NpyF32> read_npy_f32(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return Status(StatusCode::kIoError, "cannot open " + path);
  }
  const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

  static constexpr char kMagic[] = "\x93NUMPY";
  if (bytes.size() < 10 || bytes.compare(0, 6, kMagic, 6) != 0) {
    return parse_error(path, "not a .npy file");
  }
  const int major = static_cast<unsigned char>(bytes[6]);
  std::size_t header_length = 0;
  std::size_t header_start = 0;
  if (major == 1) {
    header_length = static_cast<unsigned char>(bytes[8]) |
                    (static_cast<std::size_t>(static_cast<unsigned char>(bytes[9])) << 8);
    header_start = 10;
  } else if (major == 2 || major == 3) {
    if (bytes.size() < 12) {
      return parse_error(path, "truncated header length");
    }
    for (int i = 0; i < 4; ++i) {
      header_length |= static_cast<std::size_t>(static_cast<unsigned char>(bytes[8 + i]))
                       << (8 * i);
    }
    header_start = 12;
  } else {
    return parse_error(path, "unsupported .npy version " + std::to_string(major));
  }
  if (header_start + header_length > bytes.size()) {
    return parse_error(path, "header runs past the end of the file");
  }
  const std::string header = bytes.substr(header_start, header_length);

  if (header_value(header, "descr") != "'<f4'") {
    return parse_error(path, "dtype is " + header_value(header, "descr") + ", expected '<f4'");
  }
  if (header_value(header, "fortran_order") != "False") {
    return parse_error(path, "Fortran-order arrays are not supported");
  }

  NpyF32 result;
  std::string shape_text = header_value(header, "shape");
  if (shape_text.size() < 2 || shape_text.front() != '(' || shape_text.back() != ')') {
    return parse_error(path, "malformed shape " + shape_text);
  }
  std::stringstream dims(shape_text.substr(1, shape_text.size() - 2));
  std::string dim;
  std::int64_t count = 1;
  while (std::getline(dims, dim, ',')) {
    if (dim.find_first_not_of(' ') == std::string::npos) {
      continue;
    }
    const std::int64_t extent = std::stoll(dim);
    result.shape.push_back(extent);
    count *= extent;
  }

  const std::size_t data_start = header_start + header_length;
  const std::size_t data_bytes = static_cast<std::size_t>(count) * sizeof(float);
  if (bytes.size() - data_start != data_bytes) {
    return parse_error(path, "has " + std::to_string(bytes.size() - data_start) +
                                 " data bytes, shape needs " + std::to_string(data_bytes));
  }
  result.values.resize(static_cast<std::size_t>(count));
  std::memcpy(result.values.data(), bytes.data() + data_start, data_bytes);
  return result;
}

} // namespace cookillm::testing
