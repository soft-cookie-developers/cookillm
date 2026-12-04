#include "core/device.hpp"

namespace cookillm {

std::string_view device_name(Device device) {
  switch (device) {
  case Device::kHost:
    return "host";
  case Device::kCuda:
    return "cuda";
  case Device::kMetal:
    return "metal";
  }
  return "unknown";
}

} // namespace cookillm
