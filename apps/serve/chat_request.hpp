#pragma once

// An OpenAI chat completions request, read into what the engine takes. Fields the engine cannot
// honour are refused rather than ignored, so a client never gets an answer to a question it did
// not ask.

#include "core/status.hpp"
#include "runtime/sampler.hpp"
#include "text/chat_template.hpp"

#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace cookillm::serve {

// What a request leaves unset, from the checkpoint's general.sampling.* keys.
struct SamplingDefaults {
  float temperature = 1.0f;
  float top_p = 1.0f;
  int top_k = 0;
};

struct ChatRequest {
  nlohmann::ordered_json messages; // an array
  ChatRenderOptions render;
  SamplingParams sampling;
  std::optional<int> max_tokens; // unset: as many as the window has room for
  std::vector<std::string> stop;
  bool stream = false;
  bool include_usage = false; // stream_options.include_usage
};

// kInvalidArgument naming the field at fault. `seed` is used when the request has none.
Result<ChatRequest> parse_chat_request(const nlohmann::ordered_json& body,
                                       const SamplingDefaults& defaults, std::uint64_t seed);

} // namespace cookillm::serve
