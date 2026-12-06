#include "device.hpp"

#include "cookillm/config.hpp"
#include "core/host_backend.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#endif

#include <string>

namespace cookillm::apps {

Result<DeviceChoice> parse_device(std::string_view text) {
  if (text == "cuda") {
    return DeviceChoice::kCuda;
  }
  if (text == "host") {
    return DeviceChoice::kHost;
  }
  return Status(StatusCode::kInvalidArgument,
                "device \"" + std::string(text) + "\" is not cuda or host");
}

Result<std::unique_ptr<Backend>> make_backend(DeviceChoice device) {
  if (device == DeviceChoice::kHost) {
    return std::unique_ptr<Backend>(std::make_unique<HostBackend>());
  }
#if COOKILLM_WITH_CUDA
  Result<CudaBackend> cuda = CudaBackend::create();
  COOKILLM_RETURN_IF_ERROR(cuda.status());
  return std::unique_ptr<Backend>(std::make_unique<CudaBackend>(std::move(cuda).value()));
#else
  return Status(StatusCode::kInvalidArgument, "this build has no CUDA backend; use --device host");
#endif
}

} // namespace cookillm::apps
