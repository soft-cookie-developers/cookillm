#pragma once

// The HTTP routes of cookillm-serve, in OpenAI's shapes: /v1/chat/completions (also without
// the /v1), /v1/models and /health.

#include "chat_request.hpp"
#include "chat_service.hpp"

#include <string>

namespace httplib {
class Server;
}

namespace cookillm::serve {

struct ServedModel {
  std::string alias;
  int window = 0;
  SamplingDefaults defaults;
};

// Adds the routes to `server`. The service and model must outlive it.
void add_routes(httplib::Server& server, ChatService& service, const ServedModel& model);

} // namespace cookillm::serve
