#include "io/json_file.hpp"

#include <cerrno>
#include <cstring>
#include <fstream>
#include <sstream>

namespace cookillm {

Result<nlohmann::json> read_json_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return Status(StatusCode::kIoError, "cannot open " + path + ": " + std::strerror(errno));
  }
  std::ostringstream contents;
  contents << in.rdbuf();
  if (in.bad()) {
    return Status(StatusCode::kIoError, "cannot read " + path);
  }
  nlohmann::json document =
      nlohmann::json::parse(contents.str(), nullptr, /*allow_exceptions=*/false);
  if (document.is_discarded()) {
    return Status(StatusCode::kParseError, path + " is not valid JSON");
  }
  return document;
}

} // namespace cookillm
