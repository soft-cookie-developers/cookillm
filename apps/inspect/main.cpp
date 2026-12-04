// cookillm-inspect: print a model directory's parsed config and tensor listing.
//
//   cookillm-inspect <model_dir>            config summary, then the tensor listing
//   cookillm-inspect --tensors <model_dir>  tensor listing only

#include "core/build_info.hpp"
#include "io/checkpoint.hpp"
#include "io/model_config.hpp"
#include "report.hpp"

#include <cstdio>
#include <string>
#include <string_view>

namespace {

int usage() {
  std::fputs("usage: cookillm-inspect [--tensors] <model_dir>\n", stderr);
  return 2;
}

int fail(const cookillm::Status& status) {
  std::fprintf(stderr, "cookillm-inspect: %s\n", status.to_string().c_str());
  return 1;
}

} // namespace

int main(int argc, char** argv) {
  bool tensors_only = false;
  std::string model_dir;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "--tensors") {
      tensors_only = true;
    } else if (arg.starts_with("-") || !model_dir.empty()) {
      return usage();
    } else {
      model_dir = arg;
    }
  }
  if (model_dir.empty()) {
    return usage();
  }

  if (!tensors_only) {
    cookillm::Result<cookillm::ModelConfig> config = cookillm::load_model_config(model_dir);
    if (!config.is_ok()) {
      return fail(config.status());
    }
    std::printf("build %s\n%s", cookillm::cuda_build_info().c_str(),
                cookillm::inspect::config_summary(config.value()).c_str());
  }

  cookillm::Result<cookillm::ShardedCheckpoint> checkpoint =
      cookillm::ShardedCheckpoint::open(model_dir);
  if (!checkpoint.is_ok()) {
    return fail(checkpoint.status());
  }
  std::fputs(cookillm::inspect::tensor_listing(checkpoint.value()).c_str(), stdout);
  return 0;
}
