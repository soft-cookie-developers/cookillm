// llama.cpp's side of the needle test (issue #53): greedy tokens after a prompt of token ids,
// through the public llama.h API of the llama.cpp build named in host.env, with the same cache
// format and flash attention as cookillm-generate --kv. Prints the new ids on one line.
//
// usage: generate_llamacpp <first .gguf> <ids file> <new tokens> <ubatch> f16|q4_0

#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::vector<llama_token> read_ids(const char* path) {
  std::ifstream in(path);
  std::stringstream text;
  text << in.rdbuf();
  std::string s = text.str();
  std::replace(s.begin(), s.end(), ',', ' ');
  std::istringstream values(s);
  std::vector<llama_token> ids;
  for (long id = 0; values >> id;) {
    ids.push_back(static_cast<llama_token>(id));
  }
  return ids;
}

// The lowest id among the largest logits, as cookillm's greedy sampler takes it.
llama_token argmax(const float* logits, int vocab) {
  int top = 0;
  for (int i = 1; i < vocab; ++i) {
    if (logits[i] > logits[top]) {
      top = i;
    }
  }
  return top;
}

} // namespace

int main(int argc, char** argv) {
  if (argc != 6) {
    std::fprintf(stderr, "usage: generate_llamacpp <gguf> <ids> <new tokens> <ubatch> f16|q4_0\n");
    return 2;
  }
  const std::vector<llama_token> prompt = read_ids(argv[2]);
  const int new_tokens = std::atoi(argv[3]);
  const int ubatch = std::atoi(argv[4]);
  const ggml_type type = std::string(argv[5]) == "q4_0" ? GGML_TYPE_Q4_0 : GGML_TYPE_F16;

  llama_backend_init();
  llama_model_params model_params = llama_model_default_params();
  model_params.n_gpu_layers = 99;
  llama_model* model = llama_model_load_from_file(argv[1], model_params);
  if (model == nullptr) {
    std::fprintf(stderr, "could not load %s\n", argv[1]);
    return 1;
  }
  llama_context_params ctx_params = llama_context_default_params();
  ctx_params.n_ctx = static_cast<std::uint32_t>(prompt.size() + new_tokens);
  ctx_params.n_batch = static_cast<std::uint32_t>(ubatch);
  ctx_params.n_ubatch = static_cast<std::uint32_t>(ubatch);
  ctx_params.n_seq_max = 1;
  ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
  ctx_params.type_k = type;
  ctx_params.type_v = type;
  llama_context* ctx = llama_init_from_model(model, ctx_params);
  if (ctx == nullptr) {
    std::fprintf(stderr, "could not create the context\n");
    return 1;
  }
  const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
  llama_batch_ext* batch = llama_batch_ext_init(ctx);

  llama_pos pos = 0;
  const auto feed = [&](const llama_token* ids, int count, bool last_out) {
    llama_batch_ext_clear(batch);
    for (int j = 0; j < count; ++j, ++pos) {
      const int idx = llama_batch_ext_add_token(batch, 0, ids[j]);
      llama_batch_ext_set_pos(batch, idx, &pos);
      llama_batch_ext_set_output_logits(batch, idx, last_out && j == count - 1);
    }
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0;
  };
  for (std::size_t p = 0; p < prompt.size(); p += ubatch) {
    const int count = static_cast<int>(std::min<std::size_t>(ubatch, prompt.size() - p));
    if (!feed(prompt.data() + p, count, p + count == prompt.size())) {
      std::fprintf(stderr, "decode failed at position %zu\n", p);
      return 1;
    }
  }
  std::vector<llama_token> out;
  for (int i = 0; i < new_tokens; ++i) {
    const llama_token next = argmax(llama_get_logits(ctx), vocab);
    out.push_back(next);
    if (llama_vocab_is_eog(llama_model_get_vocab(model), next) || i + 1 == new_tokens) {
      break;
    }
    if (!feed(&next, 1, true)) {
      std::fprintf(stderr, "decode failed at new token %d\n", i + 1);
      return 1;
    }
  }
  for (std::size_t i = 0; i < out.size(); ++i) {
    std::printf(i == 0 ? "%d" : " %d", out[i]);
  }
  std::printf("\n");
  llama_batch_ext_free(batch);
  llama_free(ctx);
  llama_model_free(model);
  llama_backend_free();
  return 0;
}
