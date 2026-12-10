#pragma once

// Token ids given to an app on the command line or in a file.

#include "core/status.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cookillm::apps {

// Ids separated by commas or whitespace, at least one. kInvalidArgument names the item at fault.
Result<std::vector<std::int32_t>> parse_token_ids(std::string_view text);

// parse_token_ids over the whole of a file.
Result<std::vector<std::int32_t>> read_token_ids(const std::string& path);

} // namespace cookillm::apps
