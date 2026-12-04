#pragma once

// The memory spaces a tensor can live in. Each compute backend owns one of them.

#include <string_view>

namespace cookillm {

enum class Device {
  kHost,
  kCuda,
  // Apple GPU memory. On Apple silicon it is the same physical memory as the host, but a tensor
  // marked kMetal is only valid inside the Metal buffer it was allocated from.
  kMetal,
};

// "host", "cuda" or "metal".
std::string_view device_name(Device device);

} // namespace cookillm
