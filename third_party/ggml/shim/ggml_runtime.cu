// The functions of ggml.c and ggml-backend.cpp that the vendored ggml-cuda sources call, which
// cookiLLM does not build (see README.md here). The bodies are llama.cpp's, from ggml/src/ggml.c at
// the commit in README.md, except where noted:
//
// - ggml_type_size, ggml_blck_size, ggml_type_name and ggml_is_quantized read a table of the types
//   cookiLLM hands to ggml-cuda, built from the block layouts in ggml-common.h and the names in
//   ggml.c's type_traits instead of ggml.c's table of every type; any other type aborts.
// - ggml_log_internal prints to stderr, as llama.cpp's default log callback does.
// - cookiLLM's tensors have no ggml backend buffer. A tensor's buffer is either null or
//   cookillm_ggml_weights_buffer(), which marks the checkpoint's weights: ggml-cuda asks a buffer
//   only for its usage, to clear the padding of compute buffers (none here) and to tell constant
//   weights from other data.

#include "common.cuh"
#include "ggml-backend.h"
#include "ggml_runtime.hpp"

#include <cstdarg>
#include <cstdio>

namespace {

struct TypeTraits {
  std::int64_t blck_size = 0;
  std::size_t type_size = 0;
  const char* name = nullptr;
};

TypeTraits traits(ggml_type type) {
  switch (type) {
  case GGML_TYPE_F32:
    return {1, sizeof(float), "f32"};
  case GGML_TYPE_F16:
    return {1, sizeof(ggml_half), "f16"};
  case GGML_TYPE_BF16:
    return {1, sizeof(ggml_bf16_t), "bf16"};
  case GGML_TYPE_I32:
    return {1, sizeof(std::int32_t), "i32"};
  case GGML_TYPE_Q8_0:
    return {QK8_0, sizeof(block_q8_0), "q8_0"};
  case GGML_TYPE_Q8_1:
    return {QK8_1, sizeof(block_q8_1), "q8_1"};
  case GGML_TYPE_Q4_K:
    return {QK_K, sizeof(block_q4_K), "q4_K"};
  case GGML_TYPE_Q5_K:
    return {QK_K, sizeof(block_q5_K), "q5_K"};
  case GGML_TYPE_Q6_K:
    return {QK_K, sizeof(block_q6_K), "q6_K"};
  case GGML_TYPE_IQ1_M:
    return {QK_K, sizeof(block_iq1_m), "iq1_m"};
  case GGML_TYPE_IQ2_XXS:
    return {QK_K, sizeof(block_iq2_xxs), "iq2_xxs"};
  case GGML_TYPE_IQ2_XS:
    return {QK_K, sizeof(block_iq2_xs), "iq2_xs"};
  case GGML_TYPE_IQ2_S:
    return {QK_K, sizeof(block_iq2_s), "iq2_s"};
  case GGML_TYPE_IQ3_XXS:
    return {QK_K, sizeof(block_iq3_xxs), "iq3_xxs"};
  case GGML_TYPE_IQ3_S:
    return {QK_K, sizeof(block_iq3_s), "iq3_s"};
  case GGML_TYPE_IQ4_XS:
    return {QK_K, sizeof(block_iq4_xs), "iq4_xs"};
  default:
    GGML_ABORT("ggml type %d is not one cookiLLM hands to ggml-cuda", static_cast<int>(type));
  }
}

// A distinct address for the weights buffer; ggml-cuda never looks inside a buffer.
int weights_buffer_tag = 0;

} // namespace

ggml_backend_buffer_t cookillm_ggml_weights_buffer() {
  return reinterpret_cast<ggml_backend_buffer_t>(&weights_buffer_tag);
}

int64_t ggml_blck_size(enum ggml_type type) {
  return traits(type).blck_size;
}

size_t ggml_type_size(enum ggml_type type) {
  return traits(type).type_size;
}

const char* ggml_type_name(enum ggml_type type) {
  return traits(type).name;
}

// Every type in the table with blocks of more than one value is quantized, as in ggml.c.
bool ggml_is_quantized(enum ggml_type type) {
  return traits(type).blck_size > 1;
}

int64_t ggml_nrows(const struct ggml_tensor* tensor) {
  static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");
  return tensor->ne[1] * tensor->ne[2] * tensor->ne[3];
}

int64_t ggml_nelements(const struct ggml_tensor* tensor) {
  static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");
  return tensor->ne[0] * tensor->ne[1] * tensor->ne[2] * tensor->ne[3];
}

size_t ggml_nbytes(const struct ggml_tensor* tensor) {
  for (int i = 0; i < GGML_MAX_DIMS; ++i) {
    if (tensor->ne[i] <= 0) {
      return 0;
    }
  }
  size_t nbytes;
  const size_t blck_size = ggml_blck_size(tensor->type);
  if (blck_size == 1) {
    nbytes = ggml_type_size(tensor->type);
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
      nbytes += (tensor->ne[i] - 1) * tensor->nb[i];
    }
  } else {
    nbytes = tensor->ne[0] * tensor->nb[0] / blck_size;
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
      nbytes += (tensor->ne[i] - 1) * tensor->nb[i];
    }
  }
  return nbytes;
}

size_t ggml_element_size(const struct ggml_tensor* tensor) {
  return ggml_type_size(tensor->type);
}

static bool ggml_is_contiguous_m_n(const struct ggml_tensor* tensor, int m, int n) {
  size_t next_nb = ggml_type_size(tensor->type);
  if (tensor->ne[0] != ggml_blck_size(tensor->type) && tensor->nb[0] != next_nb) {
    return false;
  }
  next_nb *= tensor->ne[0] / ggml_blck_size(tensor->type);
  for (int i = 1; i < n; i++) {
    if (i > m) {
      if (tensor->ne[i] != 1 && tensor->nb[i] != next_nb) {
        return false;
      }
      next_nb *= tensor->ne[i];
    } else {
      // this dimension does not need to be contiguous
      next_nb = tensor->ne[i] * tensor->nb[i];
    }
  }
  return true;
}

bool ggml_is_empty(const struct ggml_tensor* tensor) {
  for (int i = 0; i < GGML_MAX_DIMS; ++i) {
    if (tensor->ne[i] == 0) {
      // empty if any dimension has no elements
      return true;
    }
  }
  return false;
}

bool ggml_is_contiguous(const struct ggml_tensor* tensor) {
  return ggml_is_contiguous_m_n(tensor, 0, GGML_MAX_DIMS);
}

bool ggml_is_contiguously_allocated(const struct ggml_tensor* tensor) {
  return ggml_nbytes(tensor) ==
         ggml_nelements(tensor) * ggml_type_size(tensor->type) / ggml_blck_size(tensor->type);
}

bool ggml_are_same_shape(const struct ggml_tensor* t0, const struct ggml_tensor* t1) {
  static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");
  return (t0->ne[0] == t1->ne[0]) && (t0->ne[1] == t1->ne[1]) && (t0->ne[2] == t1->ne[2]) &&
         (t0->ne[3] == t1->ne[3]);
}

bool ggml_are_same_stride(const struct ggml_tensor* t0, const struct ggml_tensor* t1) {
  static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");
  return (t0->nb[0] == t1->nb[0]) && (t0->nb[1] == t1->nb[1]) && (t0->nb[2] == t1->nb[2]) &&
         (t0->nb[3] == t1->nb[3]);
}

enum ggml_prec ggml_prec_get_src(const struct ggml_tensor* a, int idx) {
  GGML_ASSERT(idx >= 0 && idx < GGML_MAX_SRC);
  switch (a->op) {
  case GGML_OP_MUL_MAT:
  case GGML_OP_MUL_MAT_ID:
    if (idx != 1) {
      return GGML_PREC_UNDEFINED;
    }
    return (enum ggml_prec)ggml_get_op_params_i32(a, 2 + idx);
  default:
    return GGML_PREC_UNDEFINED;
  };
}

void ggml_log_internal(enum ggml_log_level level, const char* format, ...) {
  (void)level;
  va_list args;
  va_start(args, format);
  std::vfprintf(stderr, format, args);
  va_end(args);
  std::fflush(stderr);
}

enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t buffer) {
  return buffer == cookillm_ggml_weights_buffer() ? GGML_BACKEND_BUFFER_USAGE_WEIGHTS
                                                  : GGML_BACKEND_BUFFER_USAGE_ANY;
}

size_t ggml_backend_buffer_get_alloc_size(ggml_backend_buffer_t buffer,
                                          const struct ggml_tensor* tensor) {
  (void)buffer;
  return ggml_nbytes(tensor);
}
