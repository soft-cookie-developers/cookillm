// int4_linear through Marlin on the GPU against the dequantize-then-matmul reference, on real
// layers of the checkpoint. Built only with COOKILLM_GPU_TESTS and labelled "gpu"; needs
// COOKILLM_MODEL_DIR and COOKILLM_REF_DIR in host.env and references from tools/ref/make_refs.sh.

#include "core/cuda_backend.hpp"
#include "core/device_arena.hpp"
#include "io/checkpoint.hpp"
#include "kernels/linear.hpp"
#include "model/weights.hpp"
#include "support/compare.hpp"
#include "support/linear_refs.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

using testing::kDownProj;
using testing::kGateProj;

// Row counts that cover each of Marlin's m-block sizes, both sides of the m8 split, partial
// blocks, and several 64-row passes. Each layer and row count is its own test, so a run can pick
// a subset with --gtest_filter, as tools/gpu/memcheck.sh does.
constexpr std::int64_t kRowCounts[] = {1, 5, 8, 16, 33, 64, 200, 256};

TensorView cuda_view(void* data, DType dtype, Dims shape) {
  return TensorView::contiguous(data, dtype, shape, Device::kCuda).value();
}

// "model.language_model.layers.0.mlp.down_proj" to "down_proj", for test names.
std::string short_name(const std::string& layer) {
  return layer.substr(layer.rfind('.') + 1);
}

// One real layer uploaded to the GPU and prepared for Marlin.
class LayerOnGpu : public ::testing::Test {
protected:
  // Loads the references and prepares `layer`; skips the test when references are missing.
  void prepare(const std::string& layer) {
    Result<testing::LinearRefs> loaded = testing::load_linear_refs(layer);
    if (!loaded.is_ok()) {
      GTEST_SKIP() << loaded.status().message();
    }
    refs_ = std::move(loaded).value();
    const ShardedCheckpoint checkpoint = ShardedCheckpoint::open(refs_.model_dir).value();
    const TensorView packed =
        upload_tensor(backend_, weights_, checkpoint, layer + ".weight_packed").value();
    const TensorView scales =
        upload_tensor(backend_, weights_, checkpoint, layer + ".weight_scale").value();
    linear_ = prepare_int4_linear(backend_, weights_, packed, scales, 128).value();
    // The uploads read from the checkpoint mapping, which closes on return.
    ASSERT_TRUE(backend_.synchronize().is_ok());
  }

  testing::LinearRefs refs_;
  Int4Linear linear_;
  CudaBackend backend_ = CudaBackend::create().value();
  DeviceArena weights_ = DeviceArena::create(backend_.allocator(), std::size_t{256} << 20).value();
  DeviceArena scratch_ = DeviceArena::create(backend_.allocator(), std::size_t{64} << 20).value();
};

class Int4LinearGpu : public LayerOnGpu,
                      public ::testing::WithParamInterface<std::tuple<const char*, std::int64_t>> {
};

TEST_P(Int4LinearGpu, MatchesDequantizeThenMatmul) {
  const auto [layer, rows] = GetParam();
  ASSERT_NO_FATAL_FAILURE(prepare(layer));
  if (IsSkipped()) {
    return;
  }
  const std::int64_t k = linear_.in_features;
  const std::int64_t n = linear_.out_features;
  ASSERT_EQ(refs_.x.shape[1], k);
  ASSERT_EQ(refs_.y.shape[1], n);
  ASSERT_LE(rows, refs_.x.shape[0]);

  const std::vector<std::uint16_t> x = testing::bf16_rows(refs_.x, rows);
  void* in = weights_.allocate(x.size() * sizeof(std::uint16_t)).value();
  void* out = weights_.allocate(static_cast<std::size_t>(rows * n) * sizeof(std::uint16_t)).value();
  ASSERT_TRUE(backend_.copy_to_device(in, x.data(), x.size() * sizeof(std::uint16_t)).is_ok());

  const Status status =
      int4_linear(backend_, cuda_view(out, DType::kBF16, Dims({rows, n})),
                  cuda_view(in, DType::kBF16, Dims({rows, k})), linear_, scratch_);
  ASSERT_TRUE(status.is_ok()) << status.to_string();
  EXPECT_EQ(scratch_.used(), 0u);

  std::vector<std::uint16_t> result(static_cast<std::size_t>(rows * n));
  ASSERT_TRUE(
      backend_.copy_to_host(result.data(), out, result.size() * sizeof(std::uint16_t)).is_ok());
  ASSERT_TRUE(backend_.synchronize().is_ok());
  const std::vector<float> got = testing::to_float(result);
  const testing::CloseStats stats =
      testing::compare_close(got, std::span(refs_.y.values).first(got.size()),
                             testing::kLinearRelative, testing::kLinearAbsoluteOfRms);
  EXPECT_EQ(stats.violations, 0u) << stats.to_string();
}

INSTANTIATE_TEST_SUITE_P(Layers, Int4LinearGpu,
                         ::testing::Combine(::testing::Values(kDownProj, kGateProj),
                                            ::testing::ValuesIn(kRowCounts)),
                         [](const ::testing::TestParamInfo<Int4LinearGpu::ParamType>& param_info) {
                           return short_name(std::get<0>(param_info.param)) + "_rows" +
                                  std::to_string(std::get<1>(param_info.param));
                         });

class MarlinScalesGpu : public LayerOnGpu, public ::testing::WithParamInterface<const char*> {};

TEST_P(MarlinScalesGpu, PreparesScalesInVllmOrder) {
  Result<testing::NpyF32> reference = testing::load_marlin_scales_ref(GetParam());
  if (!reference.is_ok()) {
    GTEST_SKIP() << reference.status().message();
  }
  ASSERT_NO_FATAL_FAILURE(prepare(GetParam()));
  if (IsSkipped()) {
    return;
  }
  ASSERT_EQ(linear_.scales.shape(), Dims({reference.value().shape[0], reference.value().shape[1]}));

  std::vector<std::uint16_t> prepared(static_cast<std::size_t>(linear_.scales.numel()));
  ASSERT_TRUE(backend_
                  .copy_to_host(prepared.data(), linear_.scales.data(),
                                prepared.size() * sizeof(std::uint16_t))
                  .is_ok());
  ASSERT_TRUE(backend_.synchronize().is_ok());
  EXPECT_EQ(testing::to_float(prepared), reference.value().values);
}

INSTANTIATE_TEST_SUITE_P(Layers, MarlinScalesGpu, ::testing::Values(kDownProj, kGateProj),
                         [](const ::testing::TestParamInfo<const char*>& param_info) {
                           return short_name(param_info.param);
                         });

TEST(Int4LinearGpuShapes, RejectsLayoutsMarlinIsNotBuiltFor) {
  CudaBackend backend = CudaBackend::create().value();
  DeviceArena arena = DeviceArena::create(backend.allocator(), std::size_t{1} << 20).value();
  void* packed = arena.allocate(64 * 32 * sizeof(std::uint32_t)).value();
  void* scales = arena.allocate(64 * 4 * sizeof(std::uint16_t)).value();
  const DeviceArena::Mark before = arena.mark();

  // Group size 64 passes the generic checks but is not instantiated.
  const auto group_64 =
      prepare_int4_linear(backend, arena, cuda_view(packed, DType::kI32, Dims({64, 32})),
                          cuda_view(scales, DType::kF16, Dims({64, 4})), 64);
  EXPECT_EQ(group_64.status().code(), StatusCode::kInvalidArgument);
  EXPECT_NE(group_64.status().message().find("group_size 64"), std::string::npos);

  // 32 output features are not a multiple of Marlin's 64-wide tiles.
  const auto narrow =
      prepare_int4_linear(backend, arena, cuda_view(packed, DType::kI32, Dims({32, 32})),
                          cuda_view(scales, DType::kF16, Dims({32, 2})), 128);
  EXPECT_EQ(narrow.status().code(), StatusCode::kInvalidArgument);
  EXPECT_NE(narrow.status().message().find("out 32"), std::string::npos);

  // A rejected layout leaves the arena as it was.
  EXPECT_EQ(arena.used(), before.offset);
}

} // namespace
} // namespace cookillm
