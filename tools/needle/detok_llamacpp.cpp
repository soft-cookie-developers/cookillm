// The text of token ids read from stdin, through the model's vocabulary, special tokens written
// out. One line of ids in, its text out.
//
// usage: detok_llamacpp <first .gguf> < ids

#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: detok_llamacpp <gguf> < ids\n");
    return 2;
  }
  llama_backend_init();
  llama_model_params params = llama_model_default_params();
  params.n_gpu_layers = 0;
  params.vocab_only = true;
  llama_model* model = llama_model_load_from_file(argv[1], params);
  if (model == nullptr) {
    std::fprintf(stderr, "could not load %s\n", argv[1]);
    return 1;
  }
  const llama_vocab* vocab = llama_model_get_vocab(model);
  std::vector<llama_token> ids;
  for (long id = 0; std::cin >> id;) {
    ids.push_back(static_cast<llama_token>(id));
  }
  std::string text(ids.size() * 16 + 64, '\0');
  int n = llama_detokenize(vocab, ids.data(), static_cast<int>(ids.size()), text.data(),
                           static_cast<int>(text.size()), false, true);
  if (n < 0) {
    text.resize(static_cast<std::size_t>(-n));
    n = llama_detokenize(vocab, ids.data(), static_cast<int>(ids.size()), text.data(),
                         static_cast<int>(text.size()), false, true);
  }
  text.resize(static_cast<std::size_t>(std::max(n, 0)));
  std::fwrite(text.data(), 1, text.size(), stdout);
  llama_model_free(model);
  llama_backend_free();
  return 0;
}
