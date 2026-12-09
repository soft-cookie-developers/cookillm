#include "options.hpp"

#include "../common/loaded_qwen4.hpp"
#include "../common/token_ids.hpp"

#include <charconv>
#include <string_view>

namespace cookillm::perplexity {
namespace {

Status bad(std::string_view flag, std::string_view value) {
  return Status(StatusCode::kInvalidArgument,
                std::string(flag) + ": cannot use \"" + std::string(value) + "\"");
}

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
  return "usage: cookillm-perplexity [options] --ids-file <path> --context <n> <model.gguf>\n"
         "\n"
         "Perplexity as llama.cpp's llama-perplexity takes it: the ids are cut into chunks of\n"
         "--context tokens, each from an empty cache, and the second half of each chunk is\n"
         "scored, every position predicting the token after it. Prints the perplexity.\n"
         "\n"
         "  --chunks <n>         chunks scored (default all the ids hold)\n"
         "  --step-tokens <n>    tokens per step (default the largest that fits)\n"
         "  --kv f16|q4_0        the attention cache format (default f16)\n"
         "  --out <path>         per scored position, in order: float32 log probability of\n"
         "                       the next token, int32 most probable token\n"
         "  --device cuda|host   where to run (default cuda)\n";
}

Result<Options> parse_options(int argc, const char* const* argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    const bool takes_value = arg == "--ids-file" || arg == "--context" || arg == "--chunks" ||
                             arg == "--step-tokens" || arg == "--kv" || arg == "--out" ||
                             arg == "--device";
    if (takes_value && i + 1 >= argc) {
      return Status(StatusCode::kInvalidArgument, std::string(arg) + ": needs a value");
    }
    const std::string_view value = takes_value ? std::string_view(argv[++i]) : std::string_view();
    if (arg == "--ids-file") {
      Result<std::vector<std::int32_t>> ids = apps::read_token_ids(std::string(value));
      if (!ids.is_ok()) {
        return Status(ids.status().code(), std::string(arg) + ": " + ids.status().message());
      }
      options.ids = std::move(ids).value();
    } else if (arg == "--context") {
      COOKILLM_ASSIGN_OR_RETURN(options.context, parse_count(arg, value, 4));
    } else if (arg == "--chunks") {
      COOKILLM_ASSIGN_OR_RETURN(options.chunks, parse_count(arg, value, 1));
    } else if (arg == "--step-tokens") {
      COOKILLM_ASSIGN_OR_RETURN(options.step_tokens, parse_count(arg, value, 1));
    } else if (arg == "--kv") {
      Result<qwen4::KvFormat> kv = apps::parse_kv_format(value);
      if (!kv.is_ok()) {
        return bad(arg, value);
      }
      options.kv = kv.value();
    } else if (arg == "--out") {
      options.out_path = value;
    } else if (arg == "--device") {
      Result<apps::DeviceChoice> device = apps::parse_device(value);
      if (!device.is_ok()) {
        return bad(arg, value);
      }
      options.device = device.value();
    } else if (arg.starts_with("-") || !options.model_path.empty()) {
      return Status(StatusCode::kInvalidArgument, std::string(arg) + ": not an option");
    } else {
      options.model_path = arg;
    }
  }
  if (options.model_path.empty() || options.ids.empty() || options.context == 0) {
    return Status(StatusCode::kInvalidArgument, "a model, --ids-file and --context are required");
  }
  const auto whole =
      static_cast<int>(options.ids.size() / static_cast<std::size_t>(options.context));
  if (whole == 0 || options.chunks > whole) {
    return Status(StatusCode::kInvalidArgument, "the ids hold " + std::to_string(whole) +
                                                    " chunks of " +
                                                    std::to_string(options.context) + " tokens");
  }
  if (options.chunks == 0) {
    options.chunks = whole;
  }
  return options;
}

} // namespace cookillm::perplexity
