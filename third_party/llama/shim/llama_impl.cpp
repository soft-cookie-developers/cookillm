// The parts of llama.cpp's src/llama-impl.cpp the vendored tokenizer calls: format(),
// replace_all() (copied as it is there) and the LLAMA_LOG sink. Unlike llama.cpp's default sink,
// which writes every level, only warnings and errors reach stderr.

#include "llama-impl.h"

#include <cstdarg>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

std::string format(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  va_list ap2;
  va_copy(ap2, ap);
  const int size = vsnprintf(nullptr, 0, fmt, ap);
  std::vector<char> buf(static_cast<std::size_t>(size) + 1);
  vsnprintf(buf.data(), buf.size(), fmt, ap2);
  va_end(ap2);
  va_end(ap);
  return std::string(buf.data(), static_cast<std::size_t>(size));
}

void replace_all(std::string& s, const std::string& search, const std::string& replace) {
  if (search.empty()) {
    return;
  }
  std::string builder;
  builder.reserve(s.length());
  size_t pos = 0;
  size_t last_pos = 0;
  while ((pos = s.find(search, last_pos)) != std::string::npos) {
    builder.append(s, last_pos, pos - last_pos);
    builder.append(replace);
    last_pos = pos + search.length();
  }
  builder.append(s, last_pos, std::string::npos);
  s = std::move(builder);
}

void llama_log_callback_default(ggml_log_level level, const char* text, void* /*user_data*/) {
  if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) {
    std::fputs(text, stderr);
  }
}

void llama_log_internal(ggml_log_level level, const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  char buffer[1024];
  va_list ap2;
  va_copy(ap2, ap);
  const int n = vsnprintf(buffer, sizeof buffer, fmt, ap);
  if (n >= 0 && static_cast<std::size_t>(n) < sizeof buffer) {
    llama_log_callback_default(level, buffer, nullptr);
  } else {
    std::vector<char> big(static_cast<std::size_t>(n) + 1);
    vsnprintf(big.data(), big.size(), fmt, ap2);
    llama_log_callback_default(level, big.data(), nullptr);
  }
  va_end(ap2);
  va_end(ap);
}
