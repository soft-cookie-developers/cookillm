#include "core/cuda_backend.hpp"

#include <utility>

namespace cookillm {

Result<CudaBackend> CudaBackend::create() {
  Stream stream;
  COOKILLM_ASSIGN_OR_RETURN(stream, Stream::create());
  return CudaBackend(std::move(stream));
}

} // namespace cookillm
