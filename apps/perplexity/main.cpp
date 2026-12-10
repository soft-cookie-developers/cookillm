// cookillm-perplexity: perplexity over chunks of a token file, as llama.cpp's llama-perplexity
// takes it, for judging a cache format against llama.cpp's with the same one (issue #22).

#include "../common/loaded_qwen4.hpp"
#include "options.hpp"
#include "runtime/logprobs.hpp"
#include "runtime/qwen4_session.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <memory>
#include <span>
#include <thread>
#include <vector>

namespace {

using cookillm::Result;
using cookillm::Status;

// One scored position, as --out writes it.
struct Record {
  float logprob = 0.0f;
  std::int32_t top1 = 0;
};
static_assert(sizeof(Record) == 8);

// Scores rows [0, nexts.size()) of `logits` ([rows, vocab]) against the tokens that came next,
// over the machine's threads.
Status score_rows(std::span<const float> logits, std::size_t vocab,
                  std::span<const std::int32_t> nexts, std::span<Record> out) {
  const std::size_t rows = nexts.size();
  const std::size_t threads =
      std::max<std::size_t>(1, std::min<std::size_t>(std::thread::hardware_concurrency(), rows));
  std::vector<Status> statuses(threads, Status::ok());
  std::vector<std::thread> workers;
  for (std::size_t w = 0; w < threads; ++w) {
    workers.emplace_back([&, w] {
      for (std::size_t r = w; r < rows; r += threads) {
        Result<cookillm::PositionScore> score =
            cookillm::score_position(logits.subspan(r * vocab, vocab), nexts[r]);
        if (!score.is_ok()) {
          statuses[w] = score.status();
          return;
        }
        out[r] = {static_cast<float>(score.value().logprob), score.value().top1};
      }
    });
  }
  for (std::thread& worker : workers) {
    worker.join();
  }
  for (const Status& status : statuses) {
    COOKILLM_RETURN_IF_ERROR(status);
  }
  return Status::ok();
}

Status run(const cookillm::perplexity::Options& options) {
  std::unique_ptr<cookillm::apps::LoadedQwen4> loaded;
  COOKILLM_ASSIGN_OR_RETURN(loaded, cookillm::apps::load_qwen4(options.model_path, options.device));
  cookillm::Qwen4Limits limits;
  limits.max_tokens = options.context;
  limits.kv = options.kv;
  limits.max_step_tokens = options.step_tokens;
  if (limits.max_step_tokens == 0) {
    COOKILLM_ASSIGN_OR_RETURN(limits.max_step_tokens,
                              cookillm::apps::default_step_tokens(*loaded, limits));
  }
  const int step = limits.max_step_tokens;
  std::fprintf(stderr, "chunks of %d tokens in steps of %d\n", options.context, step);
  Result<cookillm::Qwen4Session> made =
      cookillm::Qwen4Session::create(*loaded->backend, loaded->model, limits);
  COOKILLM_RETURN_IF_ERROR(made.status());
  cookillm::Qwen4Session session = std::move(made).value();
  const auto vocab = static_cast<std::size_t>(loaded->model.vocab());

  const int n = options.context;
  const int first = n / 2;
  std::vector<Record> records;
  double nll = 0.0;
  double nll2 = 0.0;
  const auto start_time = std::chrono::steady_clock::now();
  for (int chunk = 0; chunk < options.chunks; ++chunk) {
    const std::span<const std::int32_t> ids =
        std::span<const std::int32_t>(options.ids).subspan(static_cast<std::size_t>(chunk) * n, n);
    int seq = 0;
    COOKILLM_ASSIGN_OR_RETURN(seq, session.add_sequence());
    for (int p = 0; p < n; p += step) {
      const int count = std::min(step, n - p);
      const std::vector<int> seqs(static_cast<std::size_t>(count), seq);
      // The rows at positions first to n - 2, each scored against the token after it.
      std::vector<int> outputs;
      std::vector<std::int32_t> nexts;
      for (int j = 0; j < count; ++j) {
        if (p + j >= first && p + j <= n - 2) {
          outputs.push_back(j);
          nexts.push_back(ids[static_cast<std::size_t>(p + j + 1)]);
        }
      }
      std::vector<float> logits;
      COOKILLM_ASSIGN_OR_RETURN(
          logits, session.step(seqs, ids.subspan(static_cast<std::size_t>(p), count), outputs));
      if (outputs.empty()) {
        continue;
      }
      const std::size_t at = records.size();
      records.resize(at + nexts.size());
      COOKILLM_RETURN_IF_ERROR(
          score_rows(logits, vocab, nexts, std::span<Record>(records).subspan(at)));
      for (std::size_t r = at; r < records.size(); ++r) {
        nll -= records[r].logprob;
        nll2 += static_cast<double>(records[r].logprob) * records[r].logprob;
      }
    }
    COOKILLM_RETURN_IF_ERROR(session.remove_sequence(seq));
    const auto count = static_cast<double>(records.size());
    std::fprintf(
        stderr, "chunk %d of %d: perplexity so far %.4f, %.0f s\n", chunk + 1, options.chunks,
        std::exp(nll / count),
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count());
  }
  // As llama-perplexity reports it: e^(mean nll) and its standard error.
  const auto count = static_cast<double>(records.size());
  const double mean = nll / count;
  const double spread = std::sqrt(std::max(0.0, nll2 / count - mean * mean) / (count - 1));
  std::printf("perplexity %.4f +/- %.5f over %zu positions\n", std::exp(mean),
              spread * std::exp(mean), records.size());
  if (!options.out_path.empty()) {
    std::ofstream out(options.out_path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(records.data()),
              static_cast<std::streamsize>(records.size() * sizeof(Record)));
    if (!out) {
      return Status(cookillm::StatusCode::kIoError, "could not write " + options.out_path);
    }
  }
  return Status::ok();
}

} // namespace

int main(int argc, char** argv) {
  Result<cookillm::perplexity::Options> options = cookillm::perplexity::parse_options(argc, argv);
  if (!options.is_ok()) {
    std::fprintf(stderr, "cookillm-perplexity: %s\n\n%s", options.status().message().c_str(),
                 cookillm::perplexity::usage());
    return 2;
  }
  const Status status = run(options.value());
  if (!status.is_ok()) {
    std::fprintf(stderr, "cookillm-perplexity: %s\n", status.to_string().c_str());
    return 1;
  }
  return 0;
}
