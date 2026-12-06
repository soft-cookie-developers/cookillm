#include "support/checkpoint_view.hpp"

#include <span>

namespace cookillm::testing {

Result<TensorView> mapped_tensor(const ShardedCheckpoint& checkpoint, const std::string& name) {
  const CheckpointTensor tensor = checkpoint.find(name);
  if (tensor.info == nullptr) {
    return Status(StatusCode::kNotFound, "checkpoint has no tensor " + name);
  }
  const std::span<const std::byte> bytes = tensor.shard->data(*tensor.info);
  // TensorView carries no constness; the kernels only read these.
  return TensorView::contiguous(const_cast<std::byte*>(bytes.data()), tensor.info->dtype,
                                tensor.info->shape, Device::kHost);
}

} // namespace cookillm::testing
