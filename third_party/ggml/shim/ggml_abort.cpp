// ggml_abort, which llama.cpp defines in ggml.c: prints the message and aborts, as llama.cpp's
// does without an abort callback. GGML_ABORT and GGML_ASSERT call it, in the vendored CUDA
// sources and in the vendored tokenizer alike, so it is built for host-only builds too.

#include "ggml.h"

#include <cstdarg>
#include <cstdio>
#include <cstdlib>

void ggml_abort(const char* file, int line, const char* fmt, ...) {
  std::fflush(stdout);
  std::fprintf(stderr, "%s:%d: ", file, line);
  va_list args;
  va_start(args, fmt);
  std::vfprintf(stderr, fmt, args);
  va_end(args);
  std::fprintf(stderr, "\n");
  std::abort();
}
