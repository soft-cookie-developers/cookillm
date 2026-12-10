#include "kernels/ngram_embedding.hpp"

#include "cookillm/config.hpp"
#include "kernels/checks.hpp"
#include "kernels/host/ngram_embedding.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#include "kernels/cuda/ngram_embedding.hpp"
#endif

#include <string>

namespace cookillm {

using kernel_checks::check_shape;
using kernel_checks::check_tensor;
using kernel_checks::invalid;
using kernel_checks::unsupported;

Status ngram_gate(Backend& backend, const TensorView& gated, const TensorView& key,
                  const TensorView& query, const TensorView& value) {
  constexpr const char* kName = "ngram_gate";
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, key, kName, "key", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, query, kName, "query", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, gated, kName, "gated", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, value, kName, "value", DType::kF32, 2));
  COOKILLM_RETURN_IF_ERROR(check_shape(query, key.shape(), kName, "query"));
  COOKILLM_RETURN_IF_ERROR(check_shape(gated, key.shape(), kName, "gated"));
  COOKILLM_RETURN_IF_ERROR(
      check_shape(value, Dims({key.shape()[0], key.shape()[2]}), kName, "value"));
  switch (backend.device()) {
  case Device::kHost:
    host::ngram_gate(gated, key, query, value);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::ngram_gate(static_cast<CudaBackend&>(backend), gated, key, query, value);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

Status ngram_conv_add(Backend& backend, const TensorView& streams, const TensorView& gated,
                      const TensorView& in, const TensorView& state, const TensorView& weight,
                      std::int64_t dilation, const TensorView& slots, const TensorView& after) {
  constexpr const char* kName = "ngram_conv_add";
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, streams, kName, "streams", DType::kF32, 2));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, gated, kName, "gated", DType::kF32, 2));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, in, kName, "in", DType::kF32, 2));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, state, kName, "state", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, weight, kName, "weight", DType::kF32, 2));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, slots, kName, "slots", DType::kI32, 1));
  const std::int64_t n = streams.shape()[0];
  const std::int64_t channels = streams.shape()[1];
  const std::int64_t width = weight.shape()[1];
  if (width < 2 || dilation < 1) {
    return invalid(kName, "the convolution needs a width of at least 2 and a positive dilation");
  }
  COOKILLM_RETURN_IF_ERROR(check_shape(gated, streams.shape(), kName, "gated"));
  COOKILLM_RETURN_IF_ERROR(check_shape(in, streams.shape(), kName, "in"));
  COOKILLM_RETURN_IF_ERROR(check_shape(weight, Dims({channels, width}), kName, "weight"));
  COOKILLM_RETURN_IF_ERROR(check_shape(
      state, Dims({state.shape()[0], channels, (width - 1) * dilation}), kName, "state"));
  COOKILLM_RETURN_IF_ERROR(check_shape(slots, Dims({n}), kName, "slots"));
  if (after.rank() != 0) {
    COOKILLM_RETURN_IF_ERROR(check_tensor(backend, after, kName, "after", DType::kF32, 3));
    COOKILLM_RETURN_IF_ERROR(
        check_shape(after, Dims({n, channels, (width - 1) * dilation}), kName, "after"));
  }
  switch (backend.device()) {
  case Device::kHost:
    return host::ngram_conv_add(streams, gated, in, state, weight, dilation, slots, after);
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::ngram_conv_add(static_cast<CudaBackend&>(backend), streams, gated, in, state,
                                weight, dilation, slots, after);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

} // namespace cookillm
