#include "core/status.hpp"

namespace cookillm {

const char* status_code_name(StatusCode code) {
  switch (code) {
  case StatusCode::kOk:
    return "ok";
  case StatusCode::kInvalidArgument:
    return "invalid argument";
  case StatusCode::kNotFound:
    return "not found";
  case StatusCode::kIoError:
    return "io error";
  case StatusCode::kParseError:
    return "parse error";
  case StatusCode::kOutOfRange:
    return "out of range";
  case StatusCode::kOutOfMemory:
    return "out of memory";
  case StatusCode::kCudaError:
    return "cuda error";
  }
  return "unknown";
}

std::string Status::to_string() const {
  if (is_ok()) {
    return "ok";
  }
  return std::string(status_code_name(code_)) + ": " + message_;
}

Status Status::with_context(const std::string& context) const {
  if (is_ok()) {
    return *this;
  }
  return Status(code_, context + ": " + message_);
}

} // namespace cookillm
