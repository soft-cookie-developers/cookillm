#include "model/qwen4/state.hpp"

#include <cstdint>
#include <vector>

namespace cookillm::qwen4 {

Result<TensorView> zeroed(Backend& backend, DeviceArena& arena, DType dtype, const Dims& shape) {
  void* data = nullptr;
  const std::size_t bytes = static_cast<std::size_t>(shape.product()) * dtype_size(dtype);
  COOKILLM_ASSIGN_OR_RETURN(data, arena.allocate(bytes));
  TensorView view;
  COOKILLM_ASSIGN_OR_RETURN(view, TensorView::contiguous(data, dtype, shape, backend.device()));
  COOKILLM_RETURN_IF_ERROR(zero_slot(backend, view, -1));
  return view;
}

Status zero_slot(Backend& backend, const TensorView& tensor, std::int64_t slot) {
  const std::int64_t slots = tensor.shape()[0];
  const std::size_t per_slot = static_cast<std::size_t>(tensor.numel() / (slots == 0 ? 1 : slots)) *
                               dtype_size(tensor.dtype());
  const std::size_t bytes = slot < 0 ? per_slot * static_cast<std::size_t>(slots) : per_slot;
  auto* start = static_cast<std::uint8_t*>(tensor.data()) +
                (slot < 0 ? 0 : static_cast<std::size_t>(slot) * per_slot);
  const std::vector<std::uint8_t> zeros(bytes, 0);
  COOKILLM_RETURN_IF_ERROR(backend.copy_to_device(start, zeros.data(), bytes));
  // The copy reads `zeros` until the backend is done with it.
  return backend.synchronize();
}

} // namespace cookillm::qwen4
