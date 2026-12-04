#include "core/tensor_view.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <utility>

namespace cookillm {

Dims::Dims(std::initializer_list<std::int64_t> values) {
  // A literal with too many extents is a programming error. Release builds clamp so behavior
  // stays defined.
  assert(values.size() <= static_cast<std::size_t>(kMaxRank));
  rank_ = static_cast<int>(std::min<std::size_t>(values.size(), kMaxRank));
  std::copy_n(values.begin(), rank_, values_.begin());
}

Result<Dims> Dims::from(std::span<const std::int64_t> values) {
  if (values.size() > static_cast<std::size_t>(kMaxRank)) {
    return Status(StatusCode::kInvalidArgument, "rank " + std::to_string(values.size()) +
                                                    " exceeds the maximum of " +
                                                    std::to_string(kMaxRank));
  }
  Dims dims;
  dims.rank_ = static_cast<int>(values.size());
  std::copy(values.begin(), values.end(), dims.values_.begin());
  return dims;
}

std::int64_t Dims::product() const {
  std::int64_t result = 1;
  for (int i = 0; i < rank_; ++i) {
    result *= (*this)[i];
  }
  return result;
}

std::string Dims::to_string() const {
  std::string out = "[";
  for (int i = 0; i < rank_; ++i) {
    if (i > 0) {
      out += ",";
    }
    out += std::to_string((*this)[i]);
  }
  out += "]";
  return out;
}

bool operator==(const Dims& a, const Dims& b) {
  return a.rank_ == b.rank_ && std::equal(a.values().begin(), a.values().end(), b.values().begin());
}

Dims contiguous_strides(const Dims& shape) {
  Dims strides = shape;
  std::int64_t running = 1;
  for (int i = shape.rank() - 1; i >= 0; --i) {
    strides[i] = running;
    running *= shape[i];
  }
  return strides;
}

namespace {

Status check_extents(const Dims& shape) {
  for (int i = 0; i < shape.rank(); ++i) {
    if (shape[i] < 0) {
      return Status(StatusCode::kInvalidArgument, "negative extent in shape " + shape.to_string());
    }
  }
  return Status::ok();
}

Status check_dim(int dim, int rank) {
  if (dim < 0 || dim >= rank) {
    return Status(StatusCode::kOutOfRange, "dimension " + std::to_string(dim) +
                                               " out of range for rank " + std::to_string(rank));
  }
  return Status::ok();
}

} // namespace

Result<TensorView> TensorView::contiguous(void* data, DType dtype, const Dims& shape,
                                          Device device) {
  return strided(data, dtype, shape, contiguous_strides(shape), device);
}

Result<TensorView> TensorView::strided(void* data, DType dtype, const Dims& shape,
                                       const Dims& strides, Device device) {
  COOKILLM_RETURN_IF_ERROR(check_extents(shape));
  if (strides.rank() != shape.rank()) {
    return Status(StatusCode::kInvalidArgument, "strides " + strides.to_string() +
                                                    " do not match the rank of shape " +
                                                    shape.to_string());
  }
  for (int i = 0; i < strides.rank(); ++i) {
    if (strides[i] < 0) {
      return Status(StatusCode::kInvalidArgument, "negative stride in " + strides.to_string());
    }
  }
  TensorView view;
  view.data_ = data;
  view.dtype_ = dtype;
  view.device_ = device;
  view.shape_ = shape;
  view.strides_ = strides;
  return view;
}

std::int64_t TensorView::nbytes() const {
  return numel() * static_cast<std::int64_t>(dtype_size(dtype_));
}

bool TensorView::is_contiguous() const {
  std::int64_t expected = 1;
  for (int i = rank() - 1; i >= 0; --i) {
    if (shape_[i] != 1 && strides_[i] != expected) {
      return false;
    }
    expected *= shape_[i];
  }
  return true;
}

Result<std::int64_t> TensorView::element_offset(std::span<const std::int64_t> index) const {
  if (index.size() != static_cast<std::size_t>(rank())) {
    return Status(StatusCode::kInvalidArgument, "index has " + std::to_string(index.size()) +
                                                    " entries for a rank " +
                                                    std::to_string(rank()) + " tensor");
  }
  std::int64_t offset = 0;
  for (int i = 0; i < rank(); ++i) {
    const std::int64_t at = index[static_cast<std::size_t>(i)];
    if (at < 0 || at >= shape_[i]) {
      return Status(StatusCode::kOutOfRange,
                    "index " + std::to_string(at) + " out of range for dimension " +
                        std::to_string(i) + " of shape " + shape_.to_string());
    }
    offset += at * strides_[i];
  }
  return offset;
}

Result<TensorView> TensorView::narrow(int dim, std::int64_t start, std::int64_t length) const {
  COOKILLM_RETURN_IF_ERROR(check_dim(dim, rank()));
  if (start < 0 || length < 0 || start > shape_[dim] - length) {
    return Status(StatusCode::kOutOfRange, "narrow [" + std::to_string(start) + ", " +
                                               std::to_string(start + length) +
                                               ") exceeds extent " + std::to_string(shape_[dim]) +
                                               " of dimension " + std::to_string(dim));
  }
  TensorView view = *this;
  view.shape_[dim] = length;
  const std::int64_t byte_shift =
      start * strides_[dim] * static_cast<std::int64_t>(dtype_size(dtype_));
  view.data_ = static_cast<std::byte*>(data_) + byte_shift;
  return view;
}

Result<TensorView> TensorView::transpose(int dim0, int dim1) const {
  COOKILLM_RETURN_IF_ERROR(check_dim(dim0, rank()));
  COOKILLM_RETURN_IF_ERROR(check_dim(dim1, rank()));
  TensorView view = *this;
  std::swap(view.shape_[dim0], view.shape_[dim1]);
  std::swap(view.strides_[dim0], view.strides_[dim1]);
  return view;
}

} // namespace cookillm
