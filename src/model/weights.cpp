#include "model/weights.hpp"

#include <span>
#include <string>

namespace cookillm {

Result<TensorView> upload_tensor(Backend& backend, DeviceArena& arena,
                                 const ShardedCheckpoint& checkpoint, const std::string& name) {
  if (arena.device() != backend.device()) {
    return Status(StatusCode::kInvalidArgument,
                  "arena memory is on " + std::string(device_name(arena.device())) +
                      " but the backend runs on " + std::string(device_name(backend.device())));
  }
  const CheckpointTensor tensor = checkpoint.find(name);
  if (tensor.info == nullptr) {
    return Status(StatusCode::kNotFound, "checkpoint has no tensor " + name);
  }

  const std::span<const std::byte> bytes = tensor.shard->data(*tensor.info);
  const DeviceArena::Mark before = arena.mark();
  void* destination = nullptr;
  COOKILLM_ASSIGN_OR_RETURN(destination, arena.allocate(bytes.size()));
  if (!bytes.empty()) {
    const Status copied = backend.copy_to_device(destination, bytes.data(), bytes.size());
    if (!copied.is_ok()) {
      // Give the space back so a failed upload leaves the arena as it was.
      COOKILLM_RETURN_IF_ERROR(arena.release_to(before));
      return copied.with_context("uploading " + name);
    }
  }
  return TensorView::contiguous(destination, tensor.info->dtype, tensor.info->shape,
                                backend.device());
}

} // namespace cookillm
