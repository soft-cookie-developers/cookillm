// Reference for cookillm-perplexity (issue #22): llama.cpp's perplexity over the same chunks of the
// same token file, through the public llama.h API of the llama.cpp build named in host.env, with
// the scoring done batch by batch. llama-perplexity keeps a chunk's scored logits until the chunk
// ends, n_ctx / 2 rows of the vocabulary's 248,320 floats: 130 GB for a chunk of 262,144 tokens,
// more than the host holds, so this tool takes the same chunks and positions without keeping them.
//
// As llama-perplexity: chunk c is tokens [c n_ctx, (c + 1) n_ctx) from an empty cache; positions
// n_ctx / 2 to n_ctx - 2 are scored, each against the token after it; a BOS replaces the first
// token when the vocabulary adds one. The log softmax is taken in double and the most probable
// token is the lowest id on a tie, as cookillm's score_position does.
//
// Writes per scored position, in order, a float32 log probability of the next token and an int32
// most probable token, and prints the perplexity as llama-perplexity does.
//
// usage: perplexity_llamacpp <first .gguf> <ids file> <n_ctx> <chunks> <ubatch> f16|q4_0 gpu|cpu
//                            <threads> <out file>

#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

struct Record {
  float logprob;
  std::int32_t top1;
};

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

Record score(const float* logits, int vocab, llama_token next) {
  float largest = -INFINITY;
  int top = 0;
  for (int i = 0; i < vocab; ++i) {
    if (logits[i] > largest) {
      largest = logits[i];
      top = i;
    }
  }
  double sum = 0.0;
  for (int i = 0; i < vocab; ++i) {
    sum += std::exp(static_cast<double>(logits[i]) - largest);
  }
  const double logprob = static_cast<double>(logits[next]) - largest - std::log(sum);
  return {static_cast<float>(logprob), top};
}

} // namespace

int main(int argc, char** argv) {
  if (argc != 10) {
    std::fprintf(stderr, "usage: perplexity_llamacpp <gguf> <ids> <n_ctx> <chunks> <ubatch> "
                         "f16|q4_0 gpu|cpu <threads> <out>\n");
    return 2;
  }
  const char* model_path = argv[1];
  const std::vector<llama_token> tokens = read_ids(argv[2]);
  const int n_ctx = std::atoi(argv[3]);
  const int chunks = std::atoi(argv[4]);
  const int ubatch = std::atoi(argv[5]);
  const std::string cache = argv[6];
  const bool cpu = std::string(argv[7]) == "cpu";
  const int threads = std::atoi(argv[8]);
  if (static_cast<long>(tokens.size()) < static_cast<long>(n_ctx) * chunks) {
    std::fprintf(stderr, "%zu ids hold fewer than %d chunks of %d\n", tokens.size(), chunks, n_ctx);
    return 2;
  }

  llama_backend_init();
  llama_model_params model_params = llama_model_default_params();
  ggml_backend_dev_t no_devices[] = {nullptr};
  if (cpu) {
    model_params.devices = no_devices;
    model_params.n_gpu_layers = 0;
  } else {
    model_params.n_gpu_layers = 99;
  }
  llama_model* model = llama_model_load_from_file(model_path, model_params);
  if (model == nullptr) {
    std::fprintf(stderr, "could not load %s\n", model_path);
    return 1;
  }
  llama_context_params ctx_params = llama_context_default_params();
  ctx_params.n_ctx = static_cast<std::uint32_t>(n_ctx);
  ctx_params.n_batch = static_cast<std::uint32_t>(ubatch);
  ctx_params.n_ubatch = static_cast<std::uint32_t>(ubatch);
  ctx_params.n_seq_max = 1;
  ctx_params.n_threads = threads;
  ctx_params.n_threads_batch = threads;
  ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
  const ggml_type type = cache == "q4_0" ? GGML_TYPE_Q4_0 : GGML_TYPE_F16;
  ctx_params.type_k = type;
  ctx_params.type_v = type;
  if (cpu) {
    ctx_params.offload_kqv = false;
    ctx_params.op_offload = false;
  }
  llama_context* ctx = llama_init_from_model(model, ctx_params);
  if (ctx == nullptr) {
    std::fprintf(stderr, "could not create the context\n");
    return 1;
  }
  const llama_vocab* vocab = llama_model_get_vocab(model);
  const int n_vocab = llama_vocab_n_tokens(vocab);
  const bool add_bos = llama_vocab_get_add_bos(vocab);
  llama_batch_ext* batch = llama_batch_ext_init(ctx);

  const int first = n_ctx / 2;
  std::vector<Record> records;
  double nll = 0.0;
  double nll2 = 0.0;
  const unsigned workers = std::max(1u, std::thread::hardware_concurrency());
  for (int c = 0; c < chunks; ++c) {
    const long start = static_cast<long>(c) * n_ctx;
    llama_memory_clear(llama_get_memory(ctx), true);
    for (int p = 0; p < n_ctx; p += ubatch) {
      const int count = std::min(ubatch, n_ctx - p);
      llama_batch_ext_clear(batch);
      std::vector<int> scored;
      for (int j = 0; j < count; ++j) {
        const llama_pos pos = p + j;
        const llama_token id = add_bos && pos == 0 ? llama_vocab_bos(vocab) : tokens[start + pos];
        const int idx = llama_batch_ext_add_token(batch, 0, id);
        llama_batch_ext_set_pos(batch, idx, &pos);
        const bool out = pos >= first && pos <= n_ctx - 2;
        llama_batch_ext_set_output_logits(batch, idx, out);
        if (out) {
          scored.push_back(pos);
        }
      }
      if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        std::fprintf(stderr, "decode failed at chunk %d position %d\n", c, p);
        return 1;
      }
      if (scored.empty()) {
        continue;
      }
      const float* logits = llama_get_logits(ctx);
      const std::size_t at = records.size();
      records.resize(at + scored.size());
      std::vector<std::thread> pool;
      for (unsigned w = 0; w < workers; ++w) {
        pool.emplace_back([&, w] {
          for (std::size_t r = w; r < scored.size(); r += workers) {
            records[at + r] = score(logits + r * static_cast<std::size_t>(n_vocab), n_vocab,
                                    tokens[start + scored[r] + 1]);
          }
        });
      }
      for (std::thread& t : pool) {
        t.join();
      }
      for (std::size_t r = at; r < records.size(); ++r) {
        nll -= records[r].logprob;
        nll2 += static_cast<double>(records[r].logprob) * records[r].logprob;
      }
    }
    std::fprintf(stderr, "chunk %d of %d: perplexity so far %.4f\n", c + 1, chunks,
                 std::exp(nll / static_cast<double>(records.size())));
  }
  const auto count = static_cast<double>(records.size());
  const double mean = nll / count;
  const double spread = std::sqrt(std::max(0.0, nll2 / count - mean * mean) / (count - 1));
  std::printf("perplexity %.4f +/- %.5f over %zu positions\n", std::exp(mean),
              spread * std::exp(mean), records.size());
  std::ofstream out(argv[9], std::ios::binary);
  out.write(reinterpret_cast<const char*>(records.data()),
            static_cast<std::streamsize>(records.size() * sizeof(Record)));
  llama_batch_ext_free(batch);
  llama_free(ctx);
  llama_model_free(model);
  llama_backend_free();
  return out ? 0 : 1;
}
