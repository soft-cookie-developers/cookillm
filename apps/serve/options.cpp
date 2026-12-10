#include "options.hpp"

#include "../common/loaded_qwen4.hpp"

#include <charconv>
#include <string_view>

namespace cookillm::serve {
namespace {

Status bad(std::string_view flag, std::string_view value) {
  return Status(StatusCode::kInvalidArgument,
                std::string(flag) + ": cannot use \"" + std::string(value) + "\"");
}

// A whole number of at least `least`.
Result<int> parse_count(std::string_view flag, std::string_view text, int least) {
  int value = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc() || end != text.data() + text.size() || value < least) {
    return bad(flag, text);
  }
  return value;
}

} // namespace

const char* usage() {
  return "usage: cookillm-serve [options] <model.gguf>\n"
         "\n"
         "Serves the model over HTTP with OpenAI's chat completions API: /v1/chat/completions\n"
         "(streamed or not), /v1/models and /health.\n"
         "\n"
         "  --host <address>     where to listen (default 127.0.0.1)\n"
         "  --port <n>           (default 8080)\n"
         "  --alias <name>       the model's name in the API (default the file name)\n"
         "  --slots <n>          requests served at once (default 2)\n"
         "  --context <n>        tokens each request holds, prompt included (default 131072)\n"
         "  --kv f16|q4_0        the attention cache format (default q4_0)\n"
         "  --step-tokens <n>    tokens per step (default the largest that fits)\n"
         "  --device cuda|host   where to run (default cuda)\n"
         "  --mtp                draft a token ahead with the multi-token prediction block,\n"
         "                       checked by the model in the same step\n"
         "  --no-warm            skip reading the n-gram table (about 41 GB) into the page cache\n"
         "                       at startup; its rows then come from the disk on first use\n";
}

Result<Options> parse_options(int argc, const char* const* argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    const bool takes_value = arg == "--host" || arg == "--port" || arg == "--alias" ||
                             arg == "--slots" || arg == "--context" || arg == "--kv" ||
                             arg == "--step-tokens" || arg == "--device";
    if (takes_value && i + 1 >= argc) {
      return Status(StatusCode::kInvalidArgument, std::string(arg) + ": needs a value");
    }
    const std::string_view value = takes_value ? std::string_view(argv[++i]) : std::string_view();
    if (arg == "--host") {
      options.host = value;
    } else if (arg == "--port") {
      COOKILLM_ASSIGN_OR_RETURN(options.port, parse_count(arg, value, 1));
    } else if (arg == "--alias") {
      options.alias = value;
    } else if (arg == "--slots") {
      COOKILLM_ASSIGN_OR_RETURN(options.slots, parse_count(arg, value, 1));
    } else if (arg == "--context") {
      COOKILLM_ASSIGN_OR_RETURN(options.context, parse_count(arg, value, 2));
    } else if (arg == "--step-tokens") {
      COOKILLM_ASSIGN_OR_RETURN(options.step_tokens, parse_count(arg, value, 1));
    } else if (arg == "--kv") {
      Result<qwen4::KvFormat> kv = apps::parse_kv_format(value);
      if (!kv.is_ok()) {
        return bad(arg, value);
      }
      options.kv = kv.value();
    } else if (arg == "--device") {
      Result<apps::DeviceChoice> device = apps::parse_device(value);
      if (!device.is_ok()) {
        return bad(arg, value);
      }
      options.device = device.value();
    } else if (arg == "--mtp") {
      options.mtp = true;
    } else if (arg == "--no-warm") {
      options.warm_ngram = false;
    } else if (arg.starts_with("-") || !options.model.empty()) {
      return Status(StatusCode::kInvalidArgument, std::string(arg) + ": not an option");
    } else {
      options.model = arg;
    }
  }
  if (options.model.empty() || !options.model.ends_with(".gguf")) {
    return Status(StatusCode::kInvalidArgument, "a Qwen4 GGUF checkpoint is required");
  }
  const int least = options.mtp ? 2 * options.slots : options.slots;
  if (options.step_tokens != 0 && options.step_tokens < least) {
    return Status(StatusCode::kInvalidArgument,
                  options.mtp ? "--step-tokens: at least twice --slots with --mtp"
                              : "--step-tokens: at least --slots");
  }
  return options;
}

} // namespace cookillm::serve
