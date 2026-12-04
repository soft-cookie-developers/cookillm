#pragma once

// A fresh directory under the system temp dir, removed with its contents on destruction.

#include <string>

namespace cookillm::testing {

class TempDir {
public:
  TempDir();
  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;
  ~TempDir();

  const std::string& path() const { return path_; }
  std::string file(const std::string& name) const { return path_ + "/" + name; }

  // Writes `contents` to file(name), replacing any existing file.
  void write(const std::string& name, const std::string& contents) const;

private:
  std::string path_;
};

} // namespace cookillm::testing
