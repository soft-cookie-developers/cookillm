#pragma once

// Error reporting without exceptions crossing module boundaries: functions that can fail return
// Status, or Result<T> when they also produce a value.

#include <string>
#include <utility>
#include <variant>

namespace cookillm {

enum class StatusCode {
  kOk,
  kInvalidArgument,
  kNotFound,
  kIoError,
  kParseError,
  kOutOfRange,
  kOutOfMemory,
  kCudaError,
};

const char* status_code_name(StatusCode code);

class [[nodiscard]] Status {
public:
  Status() = default;
  Status(StatusCode code, std::string message) : code_(code), message_(std::move(message)) {}

  static Status ok() { return {}; }

  bool is_ok() const { return code_ == StatusCode::kOk; }
  StatusCode code() const { return code_; }
  const std::string& message() const { return message_; }

  // "<code name>: <message>", or "ok".
  std::string to_string() const;

  // Returns a copy with "<context>: " prepended to the message, for adding where an error happened
  // as it travels up the call stack.
  Status with_context(const std::string& context) const;

private:
  StatusCode code_ = StatusCode::kOk;
  std::string message_;
};

// Holds either a value or a non-ok Status.
template <typename T> class [[nodiscard]] Result {
public:
  Result(T value) : storage_(std::move(value)) {}
  Result(Status status) : storage_(std::move(status)) {}

  bool is_ok() const { return std::holds_alternative<T>(storage_); }

  // Only valid when is_ok().
  T& value() & { return std::get<T>(storage_); }
  const T& value() const& { return std::get<T>(storage_); }
  T&& value() && { return std::get<T>(std::move(storage_)); }

  // Ok status when a value is held.
  Status status() const { return is_ok() ? Status::ok() : std::get<Status>(storage_); }

private:
  std::variant<T, Status> storage_;
};

} // namespace cookillm

#define COOKILLM_CONCAT_INNER(a, b) a##b
#define COOKILLM_CONCAT(a, b) COOKILLM_CONCAT_INNER(a, b)

// Returns the Status from the enclosing function when `expr` is not ok.
#define COOKILLM_RETURN_IF_ERROR(expr)                                                             \
  do {                                                                                             \
    ::cookillm::Status cookillm_status_ = (expr);                                                  \
    if (!cookillm_status_.is_ok()) {                                                               \
      return cookillm_status_;                                                                     \
    }                                                                                              \
  } while (false)

#define COOKILLM_ASSIGN_OR_RETURN_IMPL(tmp, lhs, expr)                                             \
  auto tmp = (expr);                                                                               \
  if (!tmp.is_ok()) {                                                                              \
    return tmp.status();                                                                           \
  }                                                                                                \
  lhs = std::move(tmp).value()

// `lhs = value of expr`, or returns its Status from the enclosing function.
#define COOKILLM_ASSIGN_OR_RETURN(lhs, expr)                                                       \
  COOKILLM_ASSIGN_OR_RETURN_IMPL(COOKILLM_CONCAT(cookillm_result_, __LINE__), lhs, expr)
