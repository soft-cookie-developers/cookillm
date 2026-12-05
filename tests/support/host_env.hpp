#pragma once

// Machine-specific settings for tests that need the real checkpoint or reference files, read from
// the repository's gitignored host.env (KEY=VALUE lines). Tests skip when a value is missing.

#include <string>

namespace cookillm::testing {

// The value of `key` in host.env, or an empty string when the file or the key is absent.
std::string host_env(const std::string& key);

} // namespace cookillm::testing
