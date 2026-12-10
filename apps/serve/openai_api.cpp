#include "openai_api.hpp"

#include "httplib.h"

#include <atomic>
#include <chrono>
#include <ctime>
#include <random>
#include <string>

#include <nlohmann/json.hpp>

namespace cookillm::serve {
namespace {

using nlohmann::ordered_json;

// How long a request waits on its completion before looking at its connection again, and how
// often it looks while text is flowing.
constexpr std::chrono::milliseconds kPoll{250};

// Waits for the completion's next event, ending the generation if the client went away.
// Nothing when it did.
std::optional<CompletionEvent> next_or_gone(const httplib::Request& req, Completion& completion,
                                            std::chrono::steady_clock::time_point& checked) {
  for (;;) {
    std::optional<CompletionEvent> event = completion.next(kPoll);
    const auto now = std::chrono::steady_clock::now();
    if (!event || now - checked >= kPoll) {
      checked = now;
      if (req.is_connection_closed()) {
        completion.cancel();
        return std::nullopt;
      }
    }
    if (event) {
      return event;
    }
  }
}

// Text from the model may hold invalid UTF-8 at the end of a generation cut short: it is replaced
// rather than refused.
std::string dump(const ordered_json& json) {
  return json.dump(-1, ' ', false, ordered_json::error_handler_t::replace);
}

void send_error(httplib::Response& res, int status, const std::string& message) {
  res.status = status;
  res.set_content(dump({{"error",
                         {{"message", message},
                          {"type", status == 400 ? "invalid_request_error" : "server_error"},
                          {"code", status}}}}),
                  "application/json");
}

std::string completion_id() {
  static std::atomic<std::uint64_t> counter{0};
  static const std::uint64_t salt = std::random_device{}();
  return "chatcmpl-" + std::to_string(salt % 1000000) + "-" + std::to_string(++counter);
}

const char* finish_reason(const CompletionEvent& done) {
  return done.outcome.finish == FinishReason::kLength ? "length" : "stop";
}

ordered_json usage(int prompt_tokens, const BatchOutcome& outcome) {
  return {{"prompt_tokens", prompt_tokens},
          {"completion_tokens", outcome.new_tokens},
          {"total_tokens", prompt_tokens + outcome.new_tokens}};
}

// llama-server's timings, so the same scripts can read both.
ordered_json timings(int prompt_tokens, const BatchOutcome& outcome) {
  const double decoded = outcome.new_tokens > 1 ? outcome.new_tokens - 1 : 0;
  return {
      {"prompt_n", prompt_tokens},
      {"prompt_ms", outcome.prompt_seconds * 1e3},
      {"prompt_per_second",
       outcome.prompt_seconds > 0 ? prompt_tokens / outcome.prompt_seconds : 0.0},
      {"predicted_n", outcome.new_tokens},
      {"predicted_ms", outcome.decode_seconds * 1e3},
      {"predicted_per_second", outcome.decode_seconds > 0 ? decoded / outcome.decode_seconds : 0.0},
      {"queued_ms", outcome.queued_seconds * 1e3}};
}

ordered_json chunk(const std::string& id, std::time_t created, const ServedModel& model,
                   ordered_json choices) {
  return {{"id", id},
          {"object", "chat.completion.chunk"},
          {"created", created},
          {"model", model.alias},
          {"choices", std::move(choices)}};
}

void stream_completion(const httplib::Request& req, httplib::Response& res,
                       std::shared_ptr<Completion> completion, const ServedModel& model,
                       bool include_usage) {
  const std::string id = completion_id();
  const std::time_t created = std::time(nullptr);
  auto started = std::make_shared<bool>(false);
  auto ended = std::make_shared<bool>(false);
  auto checked = std::make_shared<std::chrono::steady_clock::time_point>();
  res.set_header("Cache-Control", "no-cache");
  res.set_chunked_content_provider(
      "text/event-stream",
      [&req, completion, &model, id, created, include_usage, started, ended,
       checked](std::size_t, httplib::DataSink& sink) {
        const auto send = [&](const ordered_json& json) {
          const std::string line = "data: " + dump(json) + "\n\n";
          return sink.write(line.data(), line.size());
        };
        if (*ended) {
          return false;
        }
        if (!*started) {
          *started = true;
          if (!send(chunk(
                  id, created, model,
                  ordered_json::array({{{"index", 0},
                                        {"delta", {{"role", "assistant"}, {"content", nullptr}}},
                                        {"finish_reason", nullptr}}})))) {
            completion->cancel();
            return false;
          }
        }
        std::optional<CompletionEvent> event = next_or_gone(req, *completion, *checked);
        if (!event) {
          return false;
        }
        ordered_json delta = ordered_json::object();
        if (!event->delta.reasoning.empty()) {
          delta["reasoning_content"] = event->delta.reasoning;
        }
        if (!event->delta.content.empty()) {
          delta["content"] = event->delta.content;
        }
        if (!delta.empty() &&
            !send(chunk(id, created, model,
                        ordered_json::array(
                            {{{"index", 0}, {"delta", delta}, {"finish_reason", nullptr}}})))) {
          completion->cancel();
          return false;
        }
        if (!event->done) {
          return true;
        }
        *ended = true;
        if (!event->outcome.status.is_ok()) {
          send({{"error",
                 {{"message", event->outcome.status.to_string()},
                  {"type", "server_error"},
                  {"code", 500}}}});
        } else {
          ordered_json last =
              chunk(id, created, model,
                    ordered_json::array({{{"index", 0},
                                          {"delta", ordered_json::object()},
                                          {"finish_reason", finish_reason(*event)}}}));
          last["timings"] = timings(completion->prompt_tokens(), event->outcome);
          send(last);
          if (include_usage) {
            ordered_json tail = chunk(id, created, model, ordered_json::array());
            tail["usage"] = usage(completion->prompt_tokens(), event->outcome);
            send(tail);
          }
        }
        const std::string end = "data: [DONE]\n\n";
        sink.write(end.data(), end.size());
        sink.done();
        return true;
      },
      // However the response ends, a write that failed included, the generation ends with it.
      [completion](bool) { completion->cancel(); });
}

void whole_completion(const httplib::Request& req, httplib::Response& res,
                      const std::shared_ptr<Completion>& completion, const ServedModel& model) {
  std::string reasoning;
  std::string content;
  std::chrono::steady_clock::time_point checked;
  for (;;) {
    std::optional<CompletionEvent> event = next_or_gone(req, *completion, checked);
    if (!event) {
      return;
    }
    reasoning += event->delta.reasoning;
    content += event->delta.content;
    if (!event->done) {
      continue;
    }
    if (!event->outcome.status.is_ok()) {
      send_error(res, event->outcome.status.code() == StatusCode::kInvalidArgument ? 400 : 500,
                 event->outcome.status.to_string());
      return;
    }
    ordered_json message = {{"role", "assistant"}, {"content", content}};
    if (!reasoning.empty()) {
      message["reasoning_content"] = reasoning;
    }
    ordered_json body = {
        {"id", completion_id()},
        {"object", "chat.completion"},
        {"created", std::time(nullptr)},
        {"model", model.alias},
        {"choices",
         ordered_json::array(
             {{{"index", 0}, {"message", message}, {"finish_reason", finish_reason(*event)}}})},
        {"usage", usage(completion->prompt_tokens(), event->outcome)},
        {"timings", timings(completion->prompt_tokens(), event->outcome)}};
    res.set_content(dump(body), "application/json");
    return;
  }
}

} // namespace

void add_routes(httplib::Server& server, ChatService& service, const ServedModel& model) {
  server.Get("/health", [](const httplib::Request&, httplib::Response& res) {
    res.set_content(R"({"status":"ok"})", "application/json");
  });
  const auto models = [&model](const httplib::Request&, httplib::Response& res) {
    res.set_content(dump({{"object", "list"},
                          {"data", ordered_json::array({{{"id", model.alias},
                                                         {"object", "model"},
                                                         {"created", 0},
                                                         {"owned_by", "cookillm"},
                                                         {"meta", {{"n_ctx", model.window}}}}})}}),
                    "application/json");
  };
  server.Get("/v1/models", models);
  server.Get("/models", models);
  const auto chat = [&service, &model](const httplib::Request& req, httplib::Response& res) {
    const ordered_json body = ordered_json::parse(req.body, nullptr, /*allow_exceptions=*/false);
    if (body.is_discarded()) {
      send_error(res, 400, "the body is not JSON");
      return;
    }
    static std::atomic<std::uint64_t> seeds{std::random_device{}()};
    Result<ChatRequest> request = parse_chat_request(body, model.defaults, seeds++);
    if (!request.is_ok()) {
      send_error(res, 400, request.status().message());
      return;
    }
    Result<std::shared_ptr<Completion>> completion = service.start(request.value());
    if (!completion.is_ok()) {
      send_error(res, 400, completion.status().message());
      return;
    }
    if (request.value().stream) {
      stream_completion(req, res, std::move(completion).value(), model,
                        request.value().include_usage);
    } else {
      whole_completion(req, res, completion.value(), model);
    }
  };
  server.Post("/v1/chat/completions", chat);
  server.Post("/chat/completions", chat);
}

} // namespace cookillm::serve
