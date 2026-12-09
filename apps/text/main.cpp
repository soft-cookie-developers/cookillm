// cookillm-text: a checkpoint's tokenizer and chat template on JSON lines, for scripts that need
// the engine's own text handling (tools/golden/check_text.py compares it with llama.cpp's).
//
// Reads one JSON request per line on stdin and writes one JSON reply per line on stdout:
//   {"encode": "<text>", "add_special": false, "parse_special": false}  ->  {"ids": [...]}
//   {"decode": [ids], "render_special": true}                          ->  {"text": "..."}
//   {"chat": [messages], "variables": {...}, "add_generation_prompt": true}
//                                                     ->  {"prompt": "...", "ids": [...]}
// A chat prompt is tokenized as llama-server tokenizes one: with special-token text parsed.
// A request that fails gets {"error": "..."} and the next line is read.

#include "core/status.hpp"
#include "io/gguf.hpp"
#include "text/chat_template.hpp"
#include "text/tokenizer.hpp"

#include <cstdio>
#include <iostream>
#include <string>
#include <utility>

#include <nlohmann/json.hpp>

namespace {

using cookillm::Result;
using cookillm::Status;
using nlohmann::ordered_json;

Result<ordered_json> reply(const cookillm::Tokenizer& tokenizer, const cookillm::ChatTemplate* chat,
                           const ordered_json& request) {
  if (request.contains("encode")) {
    std::vector<std::int32_t> ids;
    COOKILLM_ASSIGN_OR_RETURN(ids, tokenizer.encode(request["encode"].get<std::string>(),
                                                    request.value("add_special", false),
                                                    request.value("parse_special", false)));
    return ordered_json{{"ids", ids}};
  }
  if (request.contains("decode")) {
    const auto ids = request["decode"].get<std::vector<std::int32_t>>();
    std::string text;
    COOKILLM_ASSIGN_OR_RETURN(text, tokenizer.decode(ids, request.value("render_special", true)));
    return ordered_json{{"text", text}};
  }
  if (request.contains("chat")) {
    if (chat == nullptr) {
      return Status(cookillm::StatusCode::kNotFound, "the checkpoint has no chat template");
    }
    cookillm::ChatRenderOptions options;
    options.add_generation_prompt = request.value("add_generation_prompt", true);
    const ordered_json variables = request.value("variables", ordered_json::object());
    if (variables.contains("enable_thinking") && variables["enable_thinking"].is_boolean()) {
      options.enable_thinking = variables["enable_thinking"].get<bool>();
    }
    options.extra_variables_json = variables.dump();
    std::string prompt;
    COOKILLM_ASSIGN_OR_RETURN(prompt, chat->render(request["chat"].dump(), options));
    std::vector<std::int32_t> ids;
    COOKILLM_ASSIGN_OR_RETURN(ids, tokenizer.encode(prompt, /*add_special=*/true,
                                                    /*parse_special=*/true));
    return ordered_json{{"prompt", prompt}, {"ids", ids}};
  }
  return Status(cookillm::StatusCode::kInvalidArgument,
                "a request names one of encode, decode or chat");
}

Status run(const std::string& path) {
  Result<cookillm::GgufFile> file = cookillm::GgufFile::open(path);
  COOKILLM_RETURN_IF_ERROR(file.status());
  Result<cookillm::Tokenizer> loaded = cookillm::Tokenizer::load(file.value());
  COOKILLM_RETURN_IF_ERROR(loaded.status());
  const cookillm::Tokenizer& tokenizer = loaded.value();
  Result<cookillm::ChatTemplate> chat =
      cookillm::ChatTemplate::from_checkpoint(file.value(), tokenizer);
  if (!chat.is_ok() && chat.status().code() != cookillm::StatusCode::kNotFound) {
    return chat.status();
  }
  for (std::string line; std::getline(std::cin, line);) {
    ordered_json out;
    try {
      Result<ordered_json> made =
          reply(tokenizer, chat.is_ok() ? &chat.value() : nullptr, ordered_json::parse(line));
      out = made.is_ok() ? std::move(made).value()
                         : ordered_json{{"error", made.status().to_string()}};
    } catch (const std::exception& e) {
      out = ordered_json{{"error", e.what()}};
    }
    std::cout << out.dump() << '\n' << std::flush;
  }
  return Status::ok();
}

} // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: cookillm-text <model.gguf> < requests\n");
    return 2;
  }
  const Status status = run(argv[1]);
  if (!status.is_ok()) {
    std::fprintf(stderr, "cookillm-text: %s\n", status.to_string().c_str());
    return 1;
  }
  return 0;
}
