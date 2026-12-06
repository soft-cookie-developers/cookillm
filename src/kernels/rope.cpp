#include "kernels/rope.hpp"

#include "cookillm/config.hpp"
#include "kernels/checks.hpp"
#include "kernels/host/rope.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#include "kernels/cuda/rope.hpp"
#endif

#include <cmath>
#include <string>

namespace cookillm {

using kernel_checks::check_shape;
using kernel_checks::invalid;

Result<RopeTable> make_rope_table(const RopeParams& params) {
  constexpr const char* kName = "make_rope_table";
  if (params.rotary_dim <= 0 || params.rotary_dim % 2 != 0 ||
      params.rotary_dim > 2 * RopeTable::kMaxPairs) {
    return invalid(kName, "rotary_dim " + std::to_string(params.rotary_dim) +
                              " is not an even number from 2 to " +
                              std::to_string(2 * RopeTable::kMaxPairs));
  }
  if (!(params.theta > 0.0)) {
    return invalid(kName, "theta must be positive");
  }
  RopeTable table;
  table.pairs = params.rotary_dim / 2;
  const auto& section = params.mrope_section;
  const bool mrope = section[0] != 0 || section[1] != 0 || section[2] != 0;
  if (mrope && (section[0] < 0 || section[1] < 0 || section[2] < 0 ||
                section[0] + section[1] + section[2] != table.pairs)) {
    return invalid(kName, "mrope sections " + std::to_string(section[0]) + "," +
                              std::to_string(section[1]) + "," + std::to_string(section[2]) +
                              " do not add up to " + std::to_string(table.pairs) + " frequencies");
  }
  for (int j = 0; j < table.pairs; ++j) {
    // transformers: 1.0 / (theta ** (arange(0, dim, 2).float() / dim)), each step in float32. The
    // exponent is exact in float32; the power is rounded to float32 before the division.
    const double exponent = static_cast<double>(2 * j) / params.rotary_dim;
    const float power = static_cast<float>(std::pow(params.theta, exponent));
    table.inv_freq[static_cast<std::size_t>(j)] = 1.0f / power;
    // Interleaved: height takes frequencies 1, 4, 7, ... and width 2, 5, 8, ... up to three times
    // their section; everything else is temporal.
    std::uint8_t axis = 0;
    if (mrope) {
      for (int a = 1; a <= 2; ++a) {
        if (j % 3 == a && j < 3 * section[static_cast<std::size_t>(a)]) {
          axis = static_cast<std::uint8_t>(a);
        }
      }
    }
    table.axis[static_cast<std::size_t>(j)] = axis;
  }
  return table;
}

Status apply_rope(Backend& backend, const TensorView& x, const TensorView& positions,
                  const RopeTable& table) {
  constexpr const char* kName = "apply_rope";
  COOKILLM_RETURN_IF_ERROR(require_device(backend, x, "x"));
  COOKILLM_RETURN_IF_ERROR(require_device(backend, positions, "positions"));
  if (x.dtype() != DType::kBF16 || x.rank() != 3) {
    return invalid(kName, "x must be BF16 [tokens, heads, head_dim]");
  }
  if (x.shape()[2] > 1 && x.strides()[2] != 1) {
    return invalid(kName, "x does not have adjacent values within a head");
  }
  if (table.pairs <= 0 || table.pairs > RopeTable::kMaxPairs || 2 * table.pairs > x.shape()[2]) {
    return invalid(kName, "the table rotates " + std::to_string(2 * table.pairs) +
                              " values but heads have " + std::to_string(x.shape()[2]));
  }
  if (positions.dtype() != DType::kI32 || !positions.is_contiguous()) {
    return invalid(kName, "positions must be contiguous I32");
  }
  COOKILLM_RETURN_IF_ERROR(check_shape(positions, Dims({x.shape()[0], 3}), kName, "positions"));

  switch (backend.device()) {
  case Device::kHost:
    host::apply_rope(x, positions, table);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::apply_rope(static_cast<CudaBackend&>(backend), x, positions, table);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return invalid(kName, "no implementation for " + std::string(device_name(backend.device())) +
                            " in this build");
}

} // namespace cookillm
