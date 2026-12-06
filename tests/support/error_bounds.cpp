#include "support/error_bounds.hpp"

#include "core/half.hpp"
#include "core/host_backend.hpp"
#include "kernels/dequant.hpp"
#include "support/checkpoint_view.hpp"
#include "support/compare.hpp"
#include "support/refs.hpp"

#include <cmath>

namespace cookillm::testing {

double rms(std::span<const float> values) {
  double sum = 0.0;
  for (const float v : values) {
    sum += static_cast<double>(v) * v;
  }
  return values.empty() ? 0.0 : std::sqrt(sum / static_cast<double>(values.size()));
}

float round_bf16(double value) {
  return bf16_bits_to_float(float_to_bf16_bits(static_cast<float>(value)));
}

std::span<const float> first(const NpyF32& ref, std::size_t count) {
  return std::span(ref.values).first(count);
}

Result<std::vector<float>> bf16_tensor_values(const ShardedCheckpoint& checkpoint,
                                              const std::string& name) {
  TensorView view;
  COOKILLM_ASSIGN_OR_RETURN(view, mapped_tensor(checkpoint, name));
  if (view.dtype() != DType::kBF16) {
    return Status(StatusCode::kInvalidArgument, name + " is not BF16");
  }
  const auto* bits = static_cast<const std::uint16_t*>(view.data());
  return to_float(std::span(bits, static_cast<std::size_t>(view.numel())));
}

Result<std::vector<float>> abs_int4_weight(const ShardedCheckpoint& checkpoint,
                                           const std::string& name) {
  HostBackend backend;
  TensorView packed;
  COOKILLM_ASSIGN_OR_RETURN(packed, mapped_tensor(checkpoint, name + ".weight_packed"));
  TensorView scales;
  COOKILLM_ASSIGN_OR_RETURN(scales, mapped_tensor(checkpoint, name + ".weight_scale"));
  // Eight int4 values per packed word.
  const Dims shape({packed.shape()[0], packed.shape()[1] * 8});
  std::vector<float> weights(static_cast<std::size_t>(shape.product()));
  TensorView out;
  COOKILLM_ASSIGN_OR_RETURN(
      out, TensorView::contiguous(weights.data(), DType::kF32, shape, Device::kHost));
  const auto group_size = static_cast<int>(shape[1] / scales.shape()[1]);
  COOKILLM_RETURN_IF_ERROR(dequantize_int4(backend, out, packed, scales, group_size));
  for (float& w : weights) {
    w = std::abs(w);
  }
  return weights;
}

std::vector<double> carried_linear_bounds(std::span<const float> want, std::span<const float> w_abs,
                                          std::span<const float> in_got,
                                          std::span<const float> in_want, std::size_t inputs) {
  const std::size_t tokens = in_want.size() / inputs;
  const std::size_t outputs = want.size() / tokens;
  const double slack = kLinearAbsoluteOfRms * rms(want);
  std::vector<double> bounds(want.size());
  for (std::size_t t = 0; t < tokens; ++t) {
    double* row = bounds.data() + t * outputs;
    for (std::size_t j = 0; j < outputs; ++j) {
      row[j] = bf16_step(want[t * outputs + j]) + slack;
    }
    for (std::size_t i = 0; i < inputs; ++i) {
      const double delta =
          std::abs(static_cast<double>(in_got[t * inputs + i]) - in_want[t * inputs + i]);
      if (delta == 0.0) {
        continue;
      }
      for (std::size_t j = 0; j < outputs; ++j) {
        row[j] += delta * w_abs[j * inputs + i];
      }
    }
  }
  return bounds;
}

} // namespace cookillm::testing
