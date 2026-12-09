// ggml_matmul, ggml_matmul_experts and their SwiGLU forms on the GPU against llama.cpp's own CUDA
// matrix kernels, bit for bit, on real rows of every block type with a matrix kernel and every row
// length in the GGUF checkpoint. Built only with COOKILLM_GPU_TESTS and labelled "gpu"; needs
// COOKILLM_GGUF_PATH and COOKILLM_REF_DIR in host.env and references from
// tools/ref/make_mmq_refs.sh.

#include "core/cuda_backend.hpp"
#include "core/device_arena.hpp"
#include "kernels/cuda/ggml_matmul.hpp"
#include "kernels/ggml_matmul.hpp"
#include "support/mmq_refs.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

class GgmlMatmulGpuTest : public ::testing::Test {
protected:
  void SetUp() override {
    Result<std::vector<testing::MmqRef>> refs = testing::load_mmq_refs();
    if (!refs.is_ok()) {
      GTEST_SKIP() << refs.status().message();
    }
    refs_ = std::move(refs).value();
  }

  // A device copy of `size` bytes of weights of `type` with rows of `cols` values, followed by
  // the zeros llama.cpp allocates after a matrix.
  void* upload_weights(const void* bytes, std::size_t size, GgmlType type, std::int64_t cols) {
    const auto padding = static_cast<std::size_t>(ggml_matmul_padding_bytes(type, cols));
    void* device = arena_.allocate(size + padding).value();
    EXPECT_TRUE(cuda_.copy_to_device(device, bytes, size).is_ok());
    EXPECT_TRUE(cuda_.fill_zero(static_cast<char*>(device) + size, padding).is_ok());
    return device;
  }

  void* upload(const void* bytes, std::size_t size) {
    void* device = arena_.allocate(size).value();
    EXPECT_TRUE(cuda_.copy_to_device(device, bytes, size).is_ok());
    return device;
  }

  TensorView device_view(void* data, DType dtype, const Dims& shape) {
    return TensorView::contiguous(data, dtype, shape, Device::kCuda).value();
  }

  TensorView workspace(std::int64_t bytes) {
    return device_view(arena_.allocate(static_cast<std::size_t>(bytes)).value(), DType::kU8,
                       Dims({bytes}));
  }

  // The number of floats of `out` on the device, `count` rows of `width` floats spaced `stride`
  // apart, that differ in any bit from `expected`.
  std::size_t count_differences(const void* out, const std::vector<float>& expected,
                                std::int64_t width = 0, std::int64_t stride = 0) {
    if (width == 0) {
      width = stride = static_cast<std::int64_t>(expected.size());
    }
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
  std::vector<testing::MmqRef> refs_;
};

// The block types whose SwiGLU llama.cpp fuses into one MMQ.
const std::set<GgmlType> kFusedTypes = {GgmlType::kQ4_K, GgmlType::kQ5_K, GgmlType::kQ6_K,
                                        GgmlType::kQ8_0, GgmlType::kIQ4_XS};

std::string label(const testing::MmqRef& ref, const std::string& tensor, std::int64_t count,
                  const char* what) {
  return std::string(ggml_type_name(ref.type)) + " " + tensor + ", " + std::to_string(count) + " " +
         what;
}

TEST_F(GgmlMatmulGpuTest, MatchesLlamaCppBitForBit) {
  for (const testing::MmqRef& ref : refs_) {
    for (const testing::RowsCase& rc : ref.plain) {
      const testing::ProductCase& c = rc.product;
      SCOPED_TRACE(label(ref, ref.tensor, c.tokens, "columns") + ", " + std::to_string(rc.rows) +
                   " rows");
      const std::size_t bytes = static_cast<std::size_t>(rc.rows * ref.row_bytes);
      const TensorView weights =
          device_view(upload_weights(ref.weights.data(), bytes, ref.type, ref.cols), DType::kU8,
                      Dims({rc.rows, ref.row_bytes}));
      const TensorView in =
          device_view(upload(c.x.values.data(), c.x.values.size() * sizeof(float)), DType::kF32,
                      Dims({c.tokens, ref.cols}));
      const TensorView work =
          workspace(ggml_matmul_workspace_bytes(cuda_, ref.type, c.tokens, rc.rows, ref.cols));
      void* out = arena_.allocate(c.out.values.size() * sizeof(float)).value();
      Status status = ggml_matmul(cuda_, device_view(out, DType::kF32, Dims({c.tokens, rc.rows})),
                                  weights, ref.type, in, work);
      ASSERT_TRUE(status.is_ok()) << status.to_string();
      EXPECT_EQ(count_differences(out, c.out.values), 0u) << "of " << c.out.values.size();

      // The same product into a block of the columns of a wider output.
      constexpr std::int64_t kBefore = 3;
      const std::int64_t stride = rc.rows + 2 * kBefore;
      void* wide =
          arena_.allocate(static_cast<std::size_t>(c.tokens * stride) * sizeof(float)).value();
      const TensorView block = device_view(wide, DType::kF32, Dims({c.tokens, stride}))
                                   .narrow(1, kBefore, rc.rows)
                                   .value();
      status = ggml_matmul(cuda_, block, weights, ref.type, in, work);
      ASSERT_TRUE(status.is_ok()) << status.to_string();
      EXPECT_EQ(count_differences(block.data(), c.out.values, rc.rows, stride), 0u);
      arena_.reset();
    }
  }
}

TEST_F(GgmlMatmulGpuTest, GluMatchesLlamaCppBitForBit) {
  for (const testing::MmqRef& ref : refs_) {
    int fused = 0;
    for (const testing::RowsCase& rc : ref.glu) {
      const testing::ProductCase& c = rc.product;
      SCOPED_TRACE(label(ref, ref.tensor, c.tokens, "columns") + ", " + std::to_string(rc.rows) +
                   " rows");
      const std::size_t bytes = static_cast<std::size_t>(rc.rows * ref.row_bytes);
      const Dims shape({rc.rows, ref.row_bytes});
      const TensorView gate = device_view(
          upload_weights(ref.weights.data(), bytes, ref.type, ref.cols), DType::kU8, shape);
      const TensorView up = device_view(
          upload_weights(ref.weights.data() + bytes, bytes, ref.type, ref.cols), DType::kU8, shape);
      const TensorView in =
          device_view(upload(c.x.values.data(), c.x.values.size() * sizeof(float)), DType::kF32,
                      Dims({c.tokens, ref.cols}));
      fused += cuda::ggml_matmul_fuses_glu(gate, ref.type, in) ? 1 : 0;
      void* out = arena_.allocate(c.out.values.size() * sizeof(float)).value();
      const Status status = ggml_matmul_glu(
          cuda_, device_view(out, DType::kF32, Dims({c.tokens, rc.rows})), gate, up, ref.type, in,
          workspace(ggml_matmul_glu_workspace_bytes(cuda_, ref.type, c.tokens, rc.rows, ref.cols)));
      ASSERT_TRUE(status.is_ok()) << status.to_string();
      EXPECT_EQ(count_differences(out, c.out.values), 0u) << "of " << c.out.values.size();
      arena_.reset();
    }
    // The references size one case of every type llama.cpp fuses so that it fuses.
    if (kFusedTypes.contains(ref.type)) {
      EXPECT_EQ(fused, 1) << ggml_type_name(ref.type) << " " << ref.tensor;
    }
  }
}

TEST_F(GgmlMatmulGpuTest, ExpertsMatchLlamaCppBitForBit) {
  for (const testing::MmqRef& ref : refs_) {
    int fused = 0;
    for (std::size_t i = 0; i < ref.expert_cases.size(); ++i) {
      for (const bool glu : {false, true}) {
        const testing::ProductCase& c = glu ? ref.expert_glu_cases[i] : ref.expert_cases[i];
        SCOPED_TRACE(label(ref, ref.expert_tensor, c.tokens, "tokens") + ", " +
                     std::to_string(c.n_in) + " activation rows each" + (glu ? ", SwiGLU" : ""));
        const Dims shape({ref.experts, ref.expert_rows, ref.expert_row_bytes});
        const TensorView gate =
            device_view(upload_weights(ref.expert_weights.data(), ref.expert_weights.size(),
                                       ref.type, ref.expert_cols),
                        DType::kU8, shape);
        const TensorView up =
            device_view(upload_weights(ref.expert_up_weights.data(), ref.expert_up_weights.size(),
                                       ref.type, ref.expert_cols),
                        DType::kU8, shape);
        const TensorView in =
            device_view(upload(c.x.values.data(), c.x.values.size() * sizeof(float)), DType::kF32,
                        Dims({c.tokens, c.n_in, ref.expert_cols}));
        const TensorView ids =
            device_view(upload(c.ids.data(), c.ids.size() * sizeof(std::int32_t)), DType::kI32,
                        Dims({c.tokens, ref.slots}));
        if (glu) {
          fused += cuda::ggml_matmul_experts_fuses_glu(gate, ref.type, in, ids) ? 1 : 0;
        }
        void* out = arena_.allocate(c.out.values.size() * sizeof(float)).value();
        const TensorView out_view =
            device_view(out, DType::kF32, Dims({c.tokens, ref.slots, ref.expert_rows}));
        const Status status =
            glu ? ggml_matmul_experts_glu(cuda_, out_view, gate, up, ref.type, in, ids,
                                          workspace(ggml_matmul_experts_glu_workspace_bytes(
                                              cuda_, ref.type, c.tokens, ref.slots, ref.experts,
                                              ref.expert_rows, ref.expert_cols)))
                : ggml_matmul_experts(cuda_, out_view, gate, ref.type, in, ids,
                                      workspace(ggml_matmul_experts_workspace_bytes(
                                          cuda_, ref.type, c.tokens, ref.slots, ref.experts,
                                          ref.expert_rows, ref.expert_cols)));
        ASSERT_TRUE(status.is_ok()) << status.to_string();
        EXPECT_EQ(count_differences(out, c.out.values), 0u) << "of " << c.out.values.size();
        arena_.reset();
      }
    }
    // One token count per number of activation rows is sized so that llama.cpp fuses.
    if (kFusedTypes.contains(ref.type) && !ref.expert_cases.empty()) {
      EXPECT_EQ(fused, 2) << ggml_type_name(ref.type) << " " << ref.expert_tensor;
    }
  }
}

} // namespace
} // namespace cookillm
