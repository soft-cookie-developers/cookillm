#include "options.hpp"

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

Result<std::vector<std::int32_t>> parse_ids(std::string_view flag, std::string_view text) {
  std::vector<std::int32_t> ids;
  while (!text.empty()) {
    const std::size_t comma = text.find(',');
    const std::string_view item = text.substr(0, comma);
    std::int32_t id = 0;
    COOKILLM_ASSIGN_OR_RETURN(id, parse_number<std::int32_t>(flag, item));
    if (id < 0) {
      return bad(flag, item);
    }
    ids.push_back(id);
    if (comma == std::string_view::npos) {
      break;
    }
    text.remove_prefix(comma + 1);
  }
  if (ids.empty()) {
    return bad(flag, text);
  }
  return ids;
}

} // namespace

const char* usage() {
  return "usage: cookillm-generate [options] --prompt-ids <id,id,...> <model_dir>\n"
         "\n"
         "Feeds the prompt one token at a time, then prints the new token ids on one line.\n"
         "Timings go to stderr.\n"
         "\n"
         "  --max-new <n>        new tokens at most (default 32)\n"
         "  --temperature <t>    0 is greedy (default 0)\n"
         "  --top-p <p>          in (0, 1] (default 1)\n"
         "  --seed <s>           for sampling (default 0)\n"
         "  --device cuda|host   where to run (default cuda)\n"
         "  --ignore-eos         keep going past the end-of-sequence tokens\n";
}

Result<Options> parse_options(int argc, const char* const* argv) {
  Options options;
  bool has_prompt = false;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    const bool takes_value = arg == "--prompt-ids" || arg == "--max-new" ||
                             arg == "--temperature" || arg == "--top-p" || arg == "--seed" ||
                             arg == "--device";
    if (takes_value && i + 1 >= argc) {
      return Status(StatusCode::kInvalidArgument, std::string(arg) + ": needs a value");
    }
    const std::string_view value = takes_value ? std::string_view(argv[++i]) : std::string_view();
    if (arg == "--prompt-ids") {
      COOKILLM_ASSIGN_OR_RETURN(options.prompt_ids, parse_ids(arg, value));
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
      if (value == "cuda") {
        options.device = DeviceChoice::kCuda;
      } else if (value == "host") {
        options.device = DeviceChoice::kHost;
      } else {
        return bad(arg, value);
      }
    } else if (arg == "--ignore-eos") {
      options.ignore_eos = true;
    } else if (arg.starts_with("-") || !options.model_dir.empty()) {
      return Status(StatusCode::kInvalidArgument, std::string(arg) + ": not an option");
    } else {
      options.model_dir = arg;
    }
  }
  if (options.model_dir.empty() || !has_prompt) {
    return Status(StatusCode::kInvalidArgument, "a model directory and --prompt-ids are required");
  }
  return options;
}

} // namespace cookillm::generate
