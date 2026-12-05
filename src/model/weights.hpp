#pragma once

// Moving checkpoint tensors into a backend's memory.

#include "core/backend.hpp"
#include "core/device_arena.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"
#include "io/checkpoint.hpp"

#include <string>

namespace cookillm {

// Copies the checkpoint tensor `name` into memory taken from `arena` and returns a contiguous view
// of the copy. The copy is queued on `backend`; the view is safe to use in later work on the same
// backend, and on the host only after backend.synchronize(). The arena must hold memory on the
// backend's device. Fails with kNotFound for an unknown name and kOutOfMemory when the arena is
// full.
Result<TensorView> upload_tensor(Backend& backend, DeviceArena& arena,
                                 const ShardedCheckpoint& checkpoint, const std::string& name);

} // namespace cookillm
