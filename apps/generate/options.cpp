#include "options.hpp"

#include "../common/loaded_qwen4.hpp"
#include "../common/token_ids.hpp"

#include <charconv>
#include <limits>
#include <string_view>

namespace cookillm::generate {
namespace {

Status bad(std::string_view flag, std::string_view value) {
  return Status(StatusCode::kInvalidArgument,
                std::string(flag) + ": cannot use \"" + std::string(value) + "\"");
}

template <typename T> Result<T> parse_number(std::string_view flag, std::string_view text) {
  T value{};
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc() || end != text.data() + text.size()) {
    return bad(flag, text);
  }
  return value;
}

// The ids, or the error naming the flag they came with.
Result<std::vector<std::int32_t>> with_flag(std::string_view flag,
                                            Result<std::vector<std::int32_t>> ids) {
  if (!ids.is_ok()) {
    return Status(ids.status().code(), std::string(flag) + ": " + ids.status().message());
  }
  return ids;
}

} // namespace

const char* usage() {
  return "usage: cookillm-generate [options] (--prompt-ids <id,id,...> | --prompt-file <path>)\n"
         "                         <model_dir>\n"
         "\n"
         "Feeds the prompt one token at a time, then prints the new token ids on one line.\n"
         "Timings go to stderr.\n"
         "\n"
         "  --prompt-file <path> the prompt ids in a file, separated by commas or whitespace\n"
         "  --max-new <n>        new tokens at most (default 32)\n"
         "  --temperature <t>    0 is greedy (default 0)\n"
         "  --top-p <p>          in (0, 1] (default 1)\n"
         "  --seed <s>           for sampling (default 0)\n"
         "  --device cuda|host   where to run (default cuda)\n"
         "  --step-tokens <n>    Qwen4: prompt tokens per step (default the largest that fits)\n"
         "  --kv f16|q4_0        Qwen4: the attention cache format (default f16)\n"
         "  --context <n>        Qwen4: tokens the cache holds (default the prompt and --max-new)\n"
         "  --mtp                Qwen4: draft a token ahead with the multi-token prediction\n"
         "                       block, checked by the model in the same step\n"
         "  --warm-ngram         Qwen4: read the n-gram table (about 41 GB) into the page cache\n"
         "                       before the prompt\n"
         "  --ignore-eos         keep going past the end-of-sequence tokens\n";
}

Result<Options> parse_options(int argc, const char* const* argv) {
  Options options;
  bool has_prompt = false;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    const bool takes_value = arg == "--prompt-ids" || arg == "--prompt-file" ||
                             arg == "--max-new" || arg == "--temperature" || arg == "--top-p" ||
                             arg == "--seed" || arg == "--device" || arg == "--step-tokens" ||
                             arg == "--kv" || arg == "--context";
    if (takes_value && i + 1 >= argc) {
      return Status(StatusCode::kInvalidArgument, std::string(arg) + ": needs a value");
    }
    const std::string_view value = takes_value ? std::string_view(argv[++i]) : std::string_view();
    if (arg == "--prompt-ids") {
      COOKILLM_ASSIGN_OR_RETURN(options.prompt_ids, with_flag(arg, apps::parse_token_ids(value)));
      has_prompt = true;
    } else if (arg == "--prompt-file") {
      COOKILLM_ASSIGN_OR_RETURN(options.prompt_ids,
                                with_flag(arg, apps::read_token_ids(std::string(value))));
      has_prompt = true;
    } else if (arg == "--max-new") {
      COOKILLM_ASSIGN_OR_RETURN(options.max_new_tokens, parse_number<int>(arg, value));
      if (options.max_new_tokens <= 0) {
        return bad(arg, value);
      }
    } else if (arg == "--temperature") {
      COOKILLM_ASSIGN_OR_RETURN(options.sampling.temperature, parse_number<float>(arg, value));
    } else if (arg == "--top-p") {
      COOKILLM_ASSIGN_OR_RETURN(options.sampling.top_p, parse_number<float>(arg, value));
    } else if (arg == "--seed") {
      COOKILLM_ASSIGN_OR_RETURN(options.sampling.seed, parse_number<std::uint64_t>(arg, value));
    } else if (arg == "--device") {
      Result<apps::DeviceChoice> device = apps::parse_device(value);
      if (!device.is_ok()) {
        return bad(arg, value);
      }
      options.device = device.value();
    } else if (arg == "--step-tokens") {
      COOKILLM_ASSIGN_OR_RETURN(options.step_tokens, parse_number<int>(arg, value));
      if (options.step_tokens <= 0) {
        return bad(arg, value);
      }
    } else if (arg == "--kv") {
      Result<qwen4::KvFormat> kv = apps::parse_kv_format(value);
      if (!kv.is_ok()) {
        return bad(arg, value);
      }
      options.kv = kv.value();
    } else if (arg == "--context") {
      COOKILLM_ASSIGN_OR_RETURN(options.context, parse_number<int>(arg, value));
      if (options.context < 0) {
        return bad(arg, value);
      }
    } else if (arg == "--mtp") {
      options.mtp = true;
    } else if (arg == "--warm-ngram") {
      options.warm_ngram = true;
    } else if (arg == "--ignore-eos") {
      options.ignore_eos = true;
    } else if (arg.starts_with("-") || !options.model_dir.empty()) {
      return Status(StatusCode::kInvalidArgument, std::string(arg) + ": not an option");
    } else {
      options.model_dir = arg;
    }
  }
  if (options.model_dir.empty() || !has_prompt) {
    return Status(StatusCode::kInvalidArgument,
                  "a model directory and --prompt-ids or --prompt-file are required");
  }
  return options;
}

} // namespace cookillm::generate
