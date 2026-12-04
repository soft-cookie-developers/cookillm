#include "support/host_env.hpp"

#include <fstream>

namespace cookillm::testing {

std::string host_env(const std::string& key) {
  std::ifstream in(COOKILLM_HOST_ENV_PATH);
  std::string line;
  const std::string prefix = key + "=";
  while (std::getline(in, line)) {
    if (line.starts_with(prefix)) {
      return line.substr(prefix.size());
    }
  }
  return {};
}

} // namespace cookillm::testing
