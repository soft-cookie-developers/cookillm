// cookillm-inspect: print a model directory's parsed config and tensor listing, or a GGUF
// checkpoint's listing.
//
//   cookillm-inspect <model_dir>            config summary, then the tensor listing
//   cookillm-inspect --tensors <model_dir>  tensor listing only
//   cookillm-inspect <first .gguf file>     tensors and metadata of every file of the checkpoint

#include "cookillm/config.hpp"
#include "core/build_info.hpp"
#include "io/checkpoint.hpp"
#include "io/gguf_checkpoint.hpp"
#include "io/model_config.hpp"
#include "report.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_build_info.hpp"
#endif

#include <cstdio>
#include <string>
#include <string_view>

namespace {

int usage() {
  std::fputs("usage: cookillm-inspect [--tensors] <model_dir>\n"
             "       cookillm-inspect <first .gguf file>\n",
             stderr);
  return 2;
}

// The compilers behind each backend in this binary, for example
// "host gcc 16.2.1, cuda nvcc 13.5.37 with gcc 16.2.1".
std::string build_line() {
  std::string line = "host " + cookillm::host_build_info();
#if COOKILLM_WITH_CUDA
  line += ", cuda " + cookillm::cuda_build_info();
#endif
  return line;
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

  if (model_dir.ends_with(".gguf")) {
    if (tensors_only) {
      return usage();
    }
    cookillm::Result<cookillm::GgufCheckpoint> gguf = cookillm::GgufCheckpoint::open(model_dir);
    if (!gguf.is_ok()) {
      return fail(gguf.status());
    }
    std::fputs(cookillm::inspect::gguf_listing(gguf.value()).c_str(), stdout);
    return 0;
  }

  if (!tensors_only) {
    cookillm::Result<cookillm::ModelConfig> config = cookillm::load_model_config(model_dir);
    if (!config.is_ok()) {
      return fail(config.status());
    }
    std::printf("build %s\n%s", build_line().c_str(),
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
