#pragma once

// A non-owning view of a tensor in host or device memory: pointer, element type, shape and strides.
// Views never allocate or free; whoever owns the memory must outlive every view of it.

#include "core/dtype.hpp"
#include "core/status.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <string>

namespace cookillm {

enum class Device { kHost, kCuda };

inline constexpr int kMaxRank = 6;

// Up to kMaxRank extents (or strides). Rank 0 is a scalar.
class Dims {
public:
  Dims() = default;
  Dims(std::initializer_list<std::int64_t> values);

  // Fails if values.size() > kMaxRank.
  static Result<Dims> from(std::span<const std::int64_t> values);

  int rank() const { return rank_; }
  std::int64_t operator[](int i) const { return values_[static_cast<std::size_t>(i)]; }
  std::int64_t& operator[](int i) { return values_[static_cast<std::size_t>(i)]; }
  std::span<const std::int64_t> values() const {
    return {values_.data(), static_cast<std::size_t>(rank_)};
  }

  // Product of the extents; 1 for rank 0.
  std::int64_t product() const;

  // "[a,b,c]", "[]" for rank 0.
  std::string to_string() const;

  friend bool operator==(const Dims& a, const Dims& b);

private:
  std::array<std::int64_t, kMaxRank> values_{};
  int rank_ = 0;
};

// Row-major strides, in elements, for a contiguous tensor of this shape.
Dims contiguous_strides(const Dims& shape);

class TensorView {
public:
  TensorView() = default;

  // A contiguous view. Fails on negative extents.
  static Result<TensorView> contiguous(void* data, DType dtype, const Dims& shape, Device device);

  // A view with explicit strides (in elements). Fails on negative extents, negative strides or a
  // rank mismatch between shape and strides.
  static Result<TensorView> strided(void* data, DType dtype, const Dims& shape, const Dims& strides,
                                    Device device);

  void* data() const { return data_; }
  DType dtype() const { return dtype_; }
  Device device() const { return device_; }
  const Dims& shape() const { return shape_; }
  const Dims& strides() const { return strides_; }
  int rank() const { return shape_.rank(); }

  std::int64_t numel() const { return shape_.product(); }

  // Bytes spanned by the elements of a contiguous view (numel * element size).
  std::int64_t nbytes() const;

  // True when strides are row-major contiguous. Dimensions of extent 1 may have any stride.
  bool is_contiguous() const;

  // Offset in elements of the element at `index` from data(). Fails on a rank mismatch or an
  // index out of range.
  Result<std::int64_t> element_offset(std::span<const std::int64_t> index) const;

  // The sub-range [start, start + length) along `dim`. Same strides, shifted data pointer.
  Result<TensorView> narrow(int dim, std::int64_t start, std::int64_t length) const;

  // Swaps two dimensions (and their strides). The result is usually not contiguous.
  Result<TensorView> transpose(int dim0, int dim1) const;

private:
  void* data_ = nullptr;
  DType dtype_ = DType::kF32;
  Device device_ = Device::kHost;
  Dims shape_;
  Dims strides_;
};

} // namespace cookillm
