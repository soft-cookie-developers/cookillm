#include "token_ids.hpp"

#include <charconv>
#include <fstream>
#include <sstream>

namespace cookillm::apps {
namespace {

bool is_separator(char c) {
  return c == ',' || c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

} // namespace

Result<std::vector<std::int32_t>> parse_token_ids(std::string_view text) {
  std::vector<std::int32_t> ids;
  std::size_t i = 0;
  while (i < text.size()) {
    if (is_separator(text[i])) {
      ++i;
      continue;
    }
    std::size_t end = i;
    while (end < text.size() && !is_separator(text[end])) {
      ++end;
    }
    const std::string_view item = text.substr(i, end - i);
    std::int32_t id = 0;
    const auto [stop, error] = std::from_chars(item.data(), item.data() + item.size(), id);
    if (error != std::errc() || stop != item.data() + item.size() || id < 0) {
      return Status(StatusCode::kInvalidArgument,
                    "\"" + std::string(item) + "\" is not a token id");
    }
    ids.push_back(id);
    i = end;
  }
  if (ids.empty()) {
    return Status(StatusCode::kInvalidArgument, "no token ids");
  }
  return ids;
}

Result<std::vector<std::int32_t>> read_token_ids(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    return Status(StatusCode::kNotFound, "cannot open " + path);
  }
  std::ostringstream text;
  text << file.rdbuf();
  Result<std::vector<std::int32_t>> ids = parse_token_ids(text.str());
  if (!ids.is_ok()) {
    return Status(ids.status().code(), path + ": " + ids.status().message());
  }
  return ids;
}

} // namespace cookillm::apps
