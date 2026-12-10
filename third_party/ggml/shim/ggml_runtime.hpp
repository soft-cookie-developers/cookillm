#pragma once

// What the shim adds to the ggml API for cookiLLM's launchers (see ggml_runtime.cu).

#include "ggml-backend.h"

// The buffer to give a ggml_tensor that views the checkpoint's weights, so ggml-cuda treats them
// as constant as it does llama.cpp's weights.
ggml_backend_buffer_t cookillm_ggml_weights_buffer();
