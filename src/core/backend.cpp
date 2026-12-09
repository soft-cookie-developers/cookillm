#include "core/backend.hpp"

#include <string>

namespace cookillm {

Result<std::unique_ptr<Recording>> Backend::record(const std::function<Status()>&) {
  return Status(StatusCode::kInvalidArgument, "this backend cannot record work");
}

Status Backend::replay(const Recording&) {
  return Status(StatusCode::kInvalidArgument, "this backend cannot replay recorded work");
}

Status require_device(const Backend& backend, const TensorView& view, std::string_view what) {
  if (view.device() == backend.device()) {
    return Status::ok();
  }
  return Status(StatusCode::kInvalidArgument,
                std::string(what) + " is on " + std::string(device_name(view.device())) +
                    " but the backend runs on " + std::string(device_name(backend.device())));
}

} // namespace cookillm
