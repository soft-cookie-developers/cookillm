#pragma once

// Reading a small JSON file (config.json, the safetensors index) into a parsed document.

#include "core/status.hpp"

#include <string>

#include <nlohmann/json.hpp>

namespace cookillm {

// Fails with kIoError if the file cannot be read and kParseError if it is not valid JSON.
Result<nlohmann::json> read_json_file(const std::string& path);

} // namespace cookillm
