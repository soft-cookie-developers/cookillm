// cookillm-serve: a Qwen4 checkpoint behind OpenAI's chat completions API, serving --slots
// requests at once.

#include "../common/loaded_model.hpp"
#include "../common/loaded_qwen4.hpp"
#include "chat_service.hpp"
#include "httplib.h"
#include "openai_api.hpp"
#include "options.hpp"
#include "runtime/batch_scheduler.hpp"
#include "runtime/qwen4_session.hpp"
#include "text/chat_template.hpp"
#include "text/tokenizer.hpp"

#include <atomic>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <thread>
#include <variant>

namespace {

using cookillm::Result;
using cookillm::Status;

// The checkpoint's general.sampling.* keys, where it has them.
cookillm::serve::SamplingDefaults sampling_defaults(const cookillm::GgufFile& file) {
  cookillm::serve::SamplingDefaults defaults;
  if (const auto* kv = file.find_metadata("general.sampling.temp");
      kv != nullptr && std::holds_alternative<float>(kv->value)) {
    defaults.temperature = std::get<float>(kv->value);
  }
  if (const auto* kv = file.find_metadata("general.sampling.top_p");
      kv != nullptr && std::holds_alternative<float>(kv->value)) {
    defaults.top_p = std::get<float>(kv->value);
  }
  if (const auto* kv = file.find_metadata("general.sampling.top_k");
      kv != nullptr && std::holds_alternative<std::int32_t>(kv->value)) {
    defaults.top_k = std::get<std::int32_t>(kv->value);
  }
  return defaults;
}

Status run(const cookillm::serve::Options& options) {
  // SIGINT and SIGTERM are taken by a thread of their own, which stops the server; every thread
  // started after this inherits the mask.
  sigset_t signals;
  sigemptyset(&signals);
  sigaddset(&signals, SIGINT);
  sigaddset(&signals, SIGTERM);
  pthread_sigmask(SIG_BLOCK, &signals, nullptr);

  std::unique_ptr<cookillm::apps::LoadedQwen4> loaded;
  cookillm::apps::LoadOptions load;
  load.mtp = options.mtp;
  load.warm_ngram = options.warm_ngram;
  load.release_weight_files = true;
  COOKILLM_ASSIGN_OR_RETURN(loaded,
                            cookillm::apps::load_qwen4(options.model, options.device, load));
  if (load.warm_ngram) {
    std::fprintf(stderr, "n-gram table read into the page cache in %.1f s\n", loaded->warm_seconds);
  }
  const cookillm::GgufFile& first = loaded->checkpoint.shards().front();
  Result<cookillm::Tokenizer> tokenizer = cookillm::Tokenizer::load(first);
  COOKILLM_RETURN_IF_ERROR(tokenizer.status());
  Result<cookillm::ChatTemplate> chat =
      cookillm::ChatTemplate::from_checkpoint(first, tokenizer.value());
  COOKILLM_RETURN_IF_ERROR(chat.status());

  cookillm::Qwen4Limits limits;
  limits.max_seqs = options.slots;
  limits.max_tokens = options.context;
  limits.kv = options.kv;
  limits.mtp = options.mtp;
  limits.max_step_tokens = options.step_tokens;
  if (limits.max_step_tokens == 0) {
    COOKILLM_ASSIGN_OR_RETURN(limits.max_step_tokens,
                              cookillm::apps::default_step_tokens(*loaded, limits));
  }
  const cookillm::qwen4::Mtp* mtp = loaded->mtp ? &*loaded->mtp : nullptr;
  std::size_t memory = 0;
  COOKILLM_ASSIGN_OR_RETURN(
      memory, cookillm::Qwen4Session::memory_bytes(*loaded->backend, loaded->model, limits, mtp));
  Result<cookillm::Qwen4Session> made =
      cookillm::Qwen4Session::create(*loaded->backend, loaded->model, limits, mtp);
  COOKILLM_RETURN_IF_ERROR(made.status());
  cookillm::Qwen4Session session = std::move(made).value();
  std::fprintf(stderr,
               "loaded in %.1f s: %d slots of %d tokens, steps of %d, %.2f GiB of cache and "
               "workspace\n",
               loaded->load_seconds, limits.max_seqs, limits.max_tokens, limits.max_step_tokens,
               cookillm::apps::gib(memory));

  cookillm::SessionStepper<cookillm::Qwen4Session> stepper(session, limits.max_seqs,
                                                           limits.max_tokens);
  cookillm::BatchScheduler scheduler(stepper);
  std::thread engine([&scheduler] { scheduler.run(); });

  cookillm::serve::ServedModel model;
  model.alias = options.alias.empty() ? std::filesystem::path(options.model).filename().string()
                                      : options.alias;
  model.window = limits.max_tokens;
  model.defaults = sampling_defaults(first);
  cookillm::serve::ChatService service(tokenizer.value(), chat.value(), scheduler,
                                       limits.max_tokens);
  httplib::Server server;
  cookillm::serve::add_routes(server, service, model);

  // Bound before the stopper starts: stop() then closes the socket whenever the signal comes, even
  // one sent during the load, which waits blocked until sigwait takes it. A stop before the accept
  // loop runs makes listen_after_bind() return at once.
  if (!server.bind_to_port(options.host, options.port)) {
    scheduler.shutdown();
    engine.join();
    return Status(cookillm::StatusCode::kInvalidArgument,
                  "cannot listen on " + options.host + ":" + std::to_string(options.port));
  }
  std::atomic<bool> stopped = false;
  std::thread stopper([&server, &stopped, signals] {
    int caught = 0;
    sigwait(&signals, &caught);
    stopped = true;
    std::fprintf(stderr, "stopping on signal %d\n", caught);
    server.stop();
  });
  std::fprintf(stderr, "serving %s on http://%s:%d\n", model.alias.c_str(), options.host.c_str(),
               options.port);
  const bool listened = server.listen_after_bind();
  scheduler.shutdown();
  engine.join();
  if (!stopped) {
    // The accept loop failed on its own and the stopper still waits; send it a signal to end.
    pthread_kill(stopper.native_handle(), SIGTERM);
  }
  stopper.join();
  if (!listened && !stopped) {
    return Status(cookillm::StatusCode::kIoError, "the server on " + options.host + ":" +
                                                      std::to_string(options.port) +
                                                      " stopped accepting connections");
  }
  return Status::ok();
}

} // namespace

int main(int argc, char** argv) {
  Result<cookillm::serve::Options> options = cookillm::serve::parse_options(argc, argv);
  if (!options.is_ok()) {
    std::fprintf(stderr, "cookillm-serve: %s\n\n%s", options.status().message().c_str(),
                 cookillm::serve::usage());
    return 2;
  }
  const Status status = run(options.value());
  if (!status.is_ok()) {
    std::fprintf(stderr, "cookillm-serve: %s\n", status.to_string().c_str());
    return 1;
  }
  return 0;
}
