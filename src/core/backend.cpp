#include "core/backend.hpp"

#include <string>

namespace cookillm {

Status require_device(const Backend& backend, const TensorView& view, std::string_view what) {
  if (view.device() == backend.device()) {
    return Status::ok();
  }
  return Status(StatusCode::kInvalidArgument,
                std::string(what) + " is on " + std::string(device_name(view.device())) +
                    " but the backend runs on " + std::string(device_name(backend.device())));
}

} // namespace cookillm
