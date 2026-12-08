#pragma once

// Allocating the zeroed per-sequence state the Qwen4 blocks keep between steps, and sizing it.

#include "core/allocator.hpp"
#include "core/backend.hpp"
#include "core/device_arena.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstddef>

namespace cookillm::qwen4 {

// A zeroed contiguous tensor from `arena`. The zeros are queued on `backend`.
Result<TensorView> zeroed(Backend& backend, DeviceArena& arena, DType dtype, const Dims& shape);

inline Result<TensorView> zeroed_f32(Backend& backend, DeviceArena& arena, const Dims& shape) {
  return zeroed(backend, arena, DType::kF32, shape);
}

// Bytes an arena gives a tensor of `shape`, rounded up to the allocation alignment.
inline std::size_t aligned_bytes(DType dtype, const Dims& shape) {
  const std::size_t bytes = static_cast<std::size_t>(shape.product()) * dtype_size(dtype);
  return (bytes + kAllocationAlignment - 1) / kAllocationAlignment * kAllocationAlignment;
}

inline std::size_t aligned_f32_bytes(const Dims& shape) {
  return aligned_bytes(DType::kF32, shape);
}

// Zeroes the part of `tensor` (first dimension: the slot) that belongs to `slot`, or all of it
// for a negative slot.
Status zero_slot(Backend& backend, const TensorView& tensor, std::int64_t slot);

} // namespace cookillm::qwen4
