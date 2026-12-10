#include "options.hpp"

#include "../common/loaded_qwen4.hpp"
#include "../common/token_ids.hpp"

#include <charconv>
#include <string_view>

namespace cookillm::score {
namespace {

Status bad(std::string_view flag, std::string_view value) {
  return Status(StatusCode::kInvalidArgument,
                std::string(flag) + ": cannot use \"" + std::string(value) + "\"");
}

Result<int> parse_count(std::string_view flag, std::string_view text) {
  int value = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc() || end != text.data() + text.size() || value <= 0) {
    return bad(flag, text);
  }
  return value;
}

} // namespace

const char* usage() {
  return "usage: cookillm-score [options] --ids-file <path> --prompt-tokens <n> <model_dir>\n"
         "\n"
         "The ids file holds a prompt followed by a reference continuation, separated by commas\n"
         "or whitespace. Two sequences run side by side over the prompt. One is fed the\n"
         "reference continuation and prints, for each position of it, the most probable tokens:\n"
         "\n"
         "  T <position> <id>:<logprob> <id>:<logprob> ...\n"
         "\n"
         "The other generates greedily for as many tokens and prints them on one line:\n"
         "\n"
         "  G <id> <id> ...\n"
         "\n"
         "Log probabilities are the log softmax of the raw logits. Memory and timings go to\n"
         "stderr.\n"
         "\n"
         "<model_dir> is a Hugging Face model directory, or the first shard of a Qwen4 GGUF\n"
         "checkpoint (a path ending in .gguf).\n"
         "\n"
         "  --top <k>            tokens printed per position (default 64)\n"
         "  --step-tokens <n>    Qwen4: tokens per step, at least 2; the prompt goes to each\n"
         "                       sequence in runs of n / 2 (default 8)\n"
         "  --kv f16|q4_0        Qwen4: the attention cache format (default f16)\n"
         "  --device cuda|host   where to run (default cuda)\n";
}

Result<Options> parse_options(int argc, const char* const* argv) {
  Options options;
  bool has_ids = false;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    const bool takes_value = arg == "--ids-file" || arg == "--prompt-tokens" || arg == "--top" ||
                             arg == "--device" || arg == "--step-tokens" || arg == "--kv";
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
      has_ids = true;
    } else if (arg == "--prompt-tokens") {
      COOKILLM_ASSIGN_OR_RETURN(options.prompt_tokens, parse_count(arg, value));
    } else if (arg == "--top") {
      COOKILLM_ASSIGN_OR_RETURN(options.top, parse_count(arg, value));
    } else if (arg == "--step-tokens") {
      COOKILLM_ASSIGN_OR_RETURN(options.step_tokens, parse_count(arg, value));
      if (options.step_tokens < 2) {
        return bad(arg, value);
      }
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
    } else if (arg.starts_with("-") || !options.model_dir.empty()) {
      return Status(StatusCode::kInvalidArgument, std::string(arg) + ": not an option");
    } else {
      options.model_dir = arg;
    }
  }
  if (options.model_dir.empty() || !has_ids || options.prompt_tokens == 0) {
    return Status(StatusCode::kInvalidArgument,
                  "a model directory, --ids-file and --prompt-tokens are required");
  }
  if (static_cast<std::size_t>(options.prompt_tokens) >= options.ids.size()) {
    return Status(StatusCode::kInvalidArgument,
                  "--prompt-tokens: " + std::to_string(options.prompt_tokens) +
                      " leaves no continuation in " + std::to_string(options.ids.size()) + " ids");
  }
  return options;
}

} // namespace cookillm::score
