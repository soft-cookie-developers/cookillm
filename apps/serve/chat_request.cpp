#include "chat_request.hpp"

#include <limits>
#include <string_view>

namespace cookillm::serve {
namespace {

using nlohmann::ordered_json;

Status refused(std::string_view field, std::string_view why) {
  return Status(StatusCode::kInvalidArgument, std::string(field) + ": " + std::string(why));
}

// The number at `field`, or `fallback` when absent or null.
Result<double> number(const ordered_json& body, const char* field, double fallback) {
  if (!body.contains(field) || body[field].is_null()) {
    return fallback;
  }
  if (!body[field].is_number()) {
    return refused(field, "must be a number");
  }
  return body[field].get<double>();
}

// Sampling fields the sampler has no counterpart for: accepted only at the value that changes
// nothing.
Status unsupported_unless(const ordered_json& body, const char* field, double neutral) {
  Result<double> value = number(body, field, neutral);
  COOKILLM_RETURN_IF_ERROR(value.status());
  if (value.value() != neutral) {
    return refused(field, "is not supported; leave it at " + std::to_string(neutral));
  }
  return Status::ok();
}

} // namespace

Result<ChatRequest> parse_chat_request(const ordered_json& body, const SamplingDefaults& defaults,
                                       std::uint64_t seed) {
  if (!body.is_object()) {
    return refused("body", "must be a JSON object");
  }
  ChatRequest request;
  if (!body.contains("messages") || !body["messages"].is_array() || body["messages"].empty()) {
    return refused("messages", "must be a non-empty array");
  }
  request.messages = body["messages"];
  for (const char* field : {"tools", "tool_choice", "functions", "response_format", "logprobs",
                            "top_logprobs", "logit_bias"}) {
    if (body.contains(field) && !body[field].is_null() &&
        !(body[field].is_boolean() && !body[field].get<bool>())) {
      return refused(field, "is not supported");
    }
  }
  COOKILLM_RETURN_IF_ERROR(unsupported_unless(body, "n", 1.0));
  COOKILLM_RETURN_IF_ERROR(unsupported_unless(body, "min_p", 0.0));
  COOKILLM_RETURN_IF_ERROR(unsupported_unless(body, "repetition_penalty", 1.0));

  Result<double> value = number(body, "temperature", defaults.temperature);
  COOKILLM_RETURN_IF_ERROR(value.status());
  request.sampling.temperature = static_cast<float>(value.value());
  value = number(body, "top_p", defaults.top_p);
  COOKILLM_RETURN_IF_ERROR(value.status());
  request.sampling.top_p = static_cast<float>(value.value());
  value = number(body, "top_k", defaults.top_k);
  COOKILLM_RETURN_IF_ERROR(value.status());
  // llama-server and vLLM both read a negative top_k as no limit.
  request.sampling.top_k = value.value() < 0 ? 0 : static_cast<int>(value.value());
  value = number(body, "presence_penalty", 0.0);
  COOKILLM_RETURN_IF_ERROR(value.status());
  request.sampling.presence_penalty = static_cast<float>(value.value());
  value = number(body, "frequency_penalty", 0.0);
  COOKILLM_RETURN_IF_ERROR(value.status());
  request.sampling.frequency_penalty = static_cast<float>(value.value());
  value = number(body, "seed", -1.0);
  COOKILLM_RETURN_IF_ERROR(value.status());
  request.sampling.seed = value.value() < 0 ? seed : static_cast<std::uint64_t>(value.value());

  for (const char* field : {"max_completion_tokens", "max_tokens"}) {
    value = number(body, field, -1.0);
    COOKILLM_RETURN_IF_ERROR(value.status());
    if (value.value() >= 0 && !request.max_tokens) {
      if (value.value() < 1 || value.value() > std::numeric_limits<int>::max()) {
        return refused(field, "must be at least 1");
      }
      request.max_tokens = static_cast<int>(value.value());
    }
  }

  if (body.contains("stop") && !body["stop"].is_null()) {
    const ordered_json& stop = body["stop"];
    if (stop.is_string()) {
      request.stop.push_back(stop.get<std::string>());
    } else if (stop.is_array()) {
      for (const ordered_json& s : stop) {
        if (!s.is_string()) {
          return refused("stop", "must be a string or an array of strings");
        }
        request.stop.push_back(s.get<std::string>());
      }
    } else {
      return refused("stop", "must be a string or an array of strings");
    }
  }

  if (body.contains("stream") && !body["stream"].is_null()) {
    if (!body["stream"].is_boolean()) {
      return refused("stream", "must be true or false");
    }
    request.stream = body["stream"].get<bool>();
  }
  if (body.contains("stream_options") && body["stream_options"].is_object()) {
    request.include_usage = body["stream_options"].value("include_usage", false);
  }

  // The template's own variables, then reasoning_effort beside them as llama-server takes it.
  ordered_json variables = ordered_json::object();
  if (body.contains("chat_template_kwargs") && !body["chat_template_kwargs"].is_null()) {
    if (!body["chat_template_kwargs"].is_object()) {
      return refused("chat_template_kwargs", "must be an object");
    }
    variables = body["chat_template_kwargs"];
  }
  if (body.contains("reasoning_effort") && !body["reasoning_effort"].is_null()) {
    if (!body["reasoning_effort"].is_string()) {
      return refused("reasoning_effort", "must be a string");
    }
    request.render.reasoning_effort = body["reasoning_effort"].get<std::string>();
  }
  request.render.extra_variables_json = variables.dump();
  request.render.add_generation_prompt = true;
  return request;
}

} // namespace cookillm::serve
