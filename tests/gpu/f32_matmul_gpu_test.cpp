// f32_matmul on the GPU against llama.cpp's own products of the checkpoint's BF16 and F32
// matrices (cuBLAS at these sizes), bit for bit, on every shape of such matrix in the GGUF
// checkpoint. Built only with COOKILLM_GPU_TESTS and labelled "gpu"; needs COOKILLM_GGUF_PATH and
// COOKILLM_REF_DIR in host.env and references from tools/ref/make_f32_refs.sh.

#include "core/cuda_backend.hpp"
#include "core/device_arena.hpp"
#include "kernels/f32_matmul.hpp"
#include "support/f32_refs.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

class F32MatmulGpuTest : public ::testing::Test {
protected:
  void SetUp() override {
    Result<std::vector<testing::F32Ref>> refs = testing::load_f32_refs();
    if (!refs.is_ok()) {
      GTEST_SKIP() << refs.status().message();
    }
    refs_ = std::move(refs).value();
  }

  void* upload(const void* bytes, std::size_t size) {
    void* device = arena_.allocate(size).value();
    EXPECT_TRUE(cuda_.copy_to_device(device, bytes, size).is_ok());
    return device;
  }

  TensorView device_view(void* data, DType dtype, const Dims& shape) {
    return TensorView::contiguous(data, dtype, shape, Device::kCuda).value();
  }

  // The floats of `count` rows of `width` on the device, spaced `stride` apart, that differ in any
  // bit from `expected`.
  std::size_t count_differences(const void* out, const std::vector<float>& expected,
                                std::int64_t width, std::int64_t stride) {
    const std::int64_t count = static_cast<std::int64_t>(expected.size()) / width;
    std::vector<float> got(static_cast<std::size_t>(count * stride));
    EXPECT_TRUE(cuda_.copy_to_host(got.data(), out, got.size() * sizeof(float)).is_ok());
    EXPECT_TRUE(cuda_.synchronize().is_ok());
    std::size_t differ = 0;
    for (std::int64_t r = 0; r < count; ++r) {
      for (std::int64_t i = 0; i < width; ++i) {
        differ +=
            std::memcmp(&got[static_cast<std::size_t>(r * stride + i)],
                        &expected[static_cast<std::size_t>(r * width + i)], sizeof(float)) != 0
                ? 1
                : 0;
      }
    }
    return differ;
  }

  CudaBackend cuda_ = CudaBackend::create().value();
  DeviceArena arena_ = DeviceArena::create(cuda_.allocator(), std::size_t{256} << 20).value();
  std::vector<testing::F32Ref> refs_;
};

TEST_F(F32MatmulGpuTest, MatchesLlamaCppBitForBit) {
  for (const testing::F32Ref& ref : refs_) {
    const TensorView weight = device_view(upload(ref.weights.data(), ref.weights.size()), ref.dtype,
                                          Dims({ref.rows, ref.cols}));
    for (const testing::ProductCase& c : ref.cases) {
      SCOPED_TRACE(std::string(dtype_name(ref.dtype)) + " " + ref.tensor + ", " +
                   std::to_string(c.tokens) + " columns");
      const TensorView in =
          device_view(upload(c.x.values.data(), c.x.values.size() * sizeof(float)), DType::kF32,
                      Dims({c.tokens, ref.cols}));
      const std::int64_t bytes = f32_matmul_workspace_bytes(cuda_, ref.dtype, c.tokens, ref.cols);
      const TensorView workspace = device_view(
          arena_.allocate(static_cast<std::size_t>(std::max<std::int64_t>(bytes, 1))).value(),
          DType::kU8, Dims({std::max<std::int64_t>(bytes, 1)}));

      // Into an output of its own, and into a block of the columns of a wider one, aligned as
      // f32_matmul asks.
      constexpr std::int64_t kBefore = kF32MatmulOutAlign;
      for (const std::int64_t stride : {ref.rows, ref.rows + 2 * kBefore}) {
        const std::int64_t offset = stride == ref.rows ? 0 : kBefore;
        void* wide =
            arena_.allocate(static_cast<std::size_t>(c.tokens * stride) * sizeof(float)).value();
        const TensorView out = device_view(wide, DType::kF32, Dims({c.tokens, stride}))
                                   .narrow(1, offset, ref.rows)
                                   .value();
        const Status status = f32_matmul(cuda_, out, in, weight, workspace);
        ASSERT_TRUE(status.is_ok()) << status.to_string();
        EXPECT_EQ(count_differences(out.data(), c.out.values, ref.rows, stride), 0u)
            << "of " << c.out.values.size() << ", output rows " << stride << " apart";
      }
    }
    arena_.reset();
  }
}

// A block that starts off the alignment cuBLAS would round differently for, so it is refused.
TEST_F(F32MatmulGpuTest, RefusesAnUnalignedOutput) {
  if (refs_.empty()) {
    GTEST_SKIP() << "no references";
  }
  const testing::F32Ref& ref = refs_.front();
  const testing::ProductCase& c = ref.cases.front();
  const TensorView weight = device_view(upload(ref.weights.data(), ref.weights.size()), ref.dtype,
                                        Dims({ref.rows, ref.cols}));
  const TensorView in = device_view(upload(c.x.values.data(), c.x.values.size() * sizeof(float)),
                                    DType::kF32, Dims({c.tokens, ref.cols}));
  const std::int64_t bytes =
      std::max<std::int64_t>(f32_matmul_workspace_bytes(cuda_, ref.dtype, c.tokens, ref.cols), 1);
  const TensorView workspace = device_view(arena_.allocate(static_cast<std::size_t>(bytes)).value(),
                                           DType::kU8, Dims({bytes}));
  const std::int64_t stride = ref.rows + kF32MatmulOutAlign;
  void* wide = arena_.allocate(static_cast<std::size_t>(c.tokens * stride) * sizeof(float)).value();
  const TensorView out =
      device_view(wide, DType::kF32, Dims({c.tokens, stride})).narrow(1, 1, ref.rows).value();
  EXPECT_EQ(f32_matmul(cuda_, out, in, weight, workspace).code(), StatusCode::kInvalidArgument);
}

} // namespace
} // namespace cookillm
