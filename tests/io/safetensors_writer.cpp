#include "safetensors_writer.hpp"

namespace cookillm::testing {

std::string safetensors_bytes_with_length(std::uint64_t length, const std::string& header,
                                          const std::string& data) {
  std::string out;
  for (int i = 0; i < 8; ++i) {
    out.push_back(static_cast<char>((length >> (8 * i)) & 0xff));
  }
  return out + header + data;
}

std::string safetensors_bytes(const std::string& header, const std::string& data) {
  return safetensors_bytes_with_length(header.size(), header, data);
}

} // namespace cookillm::testing
