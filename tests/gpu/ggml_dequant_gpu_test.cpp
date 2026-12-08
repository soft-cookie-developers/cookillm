// dequantize_ggml on the GPU against the host, on real rows of every block type in the GGUF
// checkpoint. Built only with COOKILLM_GPU_TESTS and labelled "gpu"; needs COOKILLM_GGUF_PATH and
// COOKILLM_REF_DIR in host.env and references from tools/ref/make_refs.sh.

#include "core/cuda_backend.hpp"
#include "core/device_arena.hpp"
#include "core/host_backend.hpp"
#include "kernels/dequant.hpp"
#include "support/gguf_refs.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

// CUDA may fuse d * q - m into one rounding where the host rounds the product first, so Q4_K and
// Q5_K can differ by an ulp of the product. Every other type multiplies only and must match bit
// for bit.
bool may_fuse(GgmlType type) {
  return type == GgmlType::kQ4_K || type == GgmlType::kQ5_K;
}

TEST(GgmlDequantGpu, MatchesHost) {
  Result<std::vector<testing::GgufDequantRef>> refs = testing::load_gguf_dequant_refs();
  if (!refs.is_ok()) {
    GTEST_SKIP() << refs.status().message();
  }
  CudaBackend cuda = CudaBackend::create().value();
  HostBackend host;
  DeviceArena arena = DeviceArena::create(cuda.allocator(), std::size_t{64} << 20).value();

  for (testing::GgufDequantRef& ref : refs.value()) {
    SCOPED_TRACE(std::string(ggml_type_name(ref.type)) + " " + ref.tensor);
    const Dims out_shape({ref.rows(), ref.cols});
    const Dims block_shape({ref.rows(), ref.row_bytes});

    std::vector<float> expected(ref.values.values.size());
    ASSERT_TRUE(
        dequantize_ggml(
            host,
            TensorView::contiguous(expected.data(), DType::kF32, out_shape, Device::kHost).value(),
            TensorView::contiguous(ref.blocks.data(), DType::kU8, block_shape, Device::kHost)
                .value(),
            ref.type)
            .is_ok());

    void* blocks = arena.allocate(ref.blocks.size()).value();
    void* out = arena.allocate(expected.size() * sizeof(float)).value();
    ASSERT_TRUE(cuda.copy_to_device(blocks, ref.blocks.data(), ref.blocks.size()).is_ok());
    const Status status = dequantize_ggml(
        cuda, TensorView::contiguous(out, DType::kF32, out_shape, Device::kCuda).value(),
        TensorView::contiguous(blocks, DType::kU8, block_shape, Device::kCuda).value(), ref.type);
    ASSERT_TRUE(status.is_ok()) << status.to_string();
    std::vector<float> got(expected.size());
    ASSERT_TRUE(cuda.copy_to_host(got.data(), out, got.size() * sizeof(float)).is_ok());
    ASSERT_TRUE(cuda.synchronize().is_ok());

    std::size_t differ = 0;
    std::size_t beyond = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
      if (std::memcmp(&got[i], &expected[i], sizeof(float)) == 0) {
        continue;
      }
      ++differ;
      // One rounding of a product no larger than the row's largest magnitude plus its min.
      const std::size_t row = i / static_cast<std::size_t>(ref.cols);
      const auto row_begin = expected.begin() + static_cast<std::ptrdiff_t>(row * ref.cols);
      float row_max = 0.0f;
      std::for_each(row_begin, row_begin + ref.cols,
                    [&](float v) { row_max = std::max(row_max, std::fabs(v)); });
      if (!may_fuse(ref.type) || std::fabs(got[i] - expected[i]) > 2 * row_max * 0x1p-23f) {
        ++beyond;
      }
    }
    EXPECT_EQ(beyond, 0u) << differ << " of " << got.size() << " differ";
    arena.reset();
  }
}

} // namespace
} // namespace cookillm
