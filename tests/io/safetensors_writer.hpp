#pragma once

// Builds small .safetensors files byte by byte for tests, including deliberately broken ones.

#include <cstdint>
#include <string>

namespace cookillm::testing {

// 8-byte little-endian length of `header`, then `header`, then `data`.
std::string safetensors_bytes(const std::string& header, const std::string& data);

// Same, with an explicit (possibly wrong) length prefix.
std::string safetensors_bytes_with_length(std::uint64_t length, const std::string& header,
                                          const std::string& data);

} // namespace cookillm::testing
