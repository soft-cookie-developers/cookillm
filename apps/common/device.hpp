#pragma once

// Choosing the backend an app runs on.

#include "core/backend.hpp"
#include "core/status.hpp"

#include <memory>
#include <string_view>

namespace cookillm::apps {

enum class DeviceChoice { kCuda, kHost };

// "cuda" or "host"; kInvalidArgument for anything else.
Result<DeviceChoice> parse_device(std::string_view text);

// The backend for `device`. kInvalidArgument for CUDA in a build without it.
Result<std::unique_ptr<Backend>> make_backend(DeviceChoice device);

} // namespace cookillm::apps
