// int4_linear on the host, and the Marlin scale order, against references from compressed-tensors
// and vLLM on real layers of the checkpoint. Needs COOKILLM_MODEL_DIR and COOKILLM_REF_DIR in
// host.env and references from tools/ref/make_refs.sh; skipped otherwise.

#include "core/device_arena.hpp"
#include "core/half.hpp"
#include "core/host_backend.hpp"
#include "io/checkpoint.hpp"
#include "kernels/cuda/marlin/scale_layout.hpp"
#include "kernels/linear.hpp"
#include "model/weights.hpp"
#include "support/compare.hpp"
#include "support/refs.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

using testing::kDownProj;
using testing::kGateProj;

class Int4LinearReference : public ::testing::TestWithParam<const char*> {};

TEST_P(Int4LinearReference, HostMatchesDequantizeThenMatmul) {
  const std::string layer = GetParam();
  Result<testing::LinearRefs> loaded = testing::load_linear_refs(layer);
  if (!loaded.is_ok()) {
    GTEST_SKIP() << loaded.status().message();
  }
  const testing::LinearRefs& refs = loaded.value();
  const ShardedCheckpoint checkpoint = ShardedCheckpoint::open(refs.model_dir).value();
  HostBackend backend;
  // The upload and the prepared copy of either layer, about 46 MB each.
  DeviceArena arena = DeviceArena::create(backend.allocator(), std::size_t{128} << 20).value();
  const TensorView packed =
      upload_tensor(backend, arena, checkpoint, layer + ".weight_packed").value();
  const TensorView scales =
      upload_tensor(backend, arena, checkpoint, layer + ".weight_scale").value();
  const Int4Linear weights = prepare_int4_linear(backend, arena, packed, scales, 128).value();
  ASSERT_EQ(refs.x.shape[1], weights.in_features);
  ASSERT_EQ(refs.y.shape[1], weights.out_features);

  // Two rows keep the host loop short; the GPU tests cover more.
  constexpr std::int64_t kRows = 2;
  std::vector<std::uint16_t> in = testing::bf16_rows(refs.x, kRows);
  std::vector<std::uint16_t> out(static_cast<std::size_t>(kRows * weights.out_features));
  const Status status =
      int4_linear(backend,
                  TensorView::contiguous(out.data(), DType::kBF16,
                                         Dims({kRows, weights.out_features}), Device::kHost)
                      .value(),
                  TensorView::contiguous(in.data(), DType::kBF16,
                                         Dims({kRows, weights.in_features}), Device::kHost)
                      .value(),
                  weights, arena);
  ASSERT_TRUE(status.is_ok()) << status.to_string();

  const std::vector<float> got = testing::to_float(out);
  const testing::CloseStats stats =
      testing::compare_close(got, std::span(refs.y.values).first(got.size()),
                             testing::kLinearRelative, testing::kLinearAbsoluteOfRms);
  EXPECT_EQ(stats.violations, 0u) << stats.to_string();
}

INSTANTIATE_TEST_SUITE_P(Layers, Int4LinearReference, ::testing::Values(kDownProj, kGateProj));

class MarlinScalesReference : public ::testing::TestWithParam<const char*> {};

TEST_P(MarlinScalesReference, OrderMatchesVllm) {
  const std::string layer = GetParam();
  Result<testing::LinearRefs> loaded = testing::load_linear_refs(layer);
  Result<testing::NpyF32> reference = testing::load_marlin_scales_ref(layer);
  if (!loaded.is_ok() || !reference.is_ok()) {
    GTEST_SKIP() << (loaded.is_ok() ? reference.status() : loaded.status()).message();
  }
  const ShardedCheckpoint checkpoint = ShardedCheckpoint::open(loaded.value().model_dir).value();
  HostBackend backend;
  // The scales of either layer are about 1.4 MB.
  DeviceArena arena = DeviceArena::create(backend.allocator(), std::size_t{4} << 20).value();
  const TensorView scales =
      upload_tensor(backend, arena, checkpoint, layer + ".weight_scale").value();
  const std::int64_t n = scales.shape()[0];
  const std::int64_t groups = scales.shape()[1];
  ASSERT_EQ(reference.value().shape, (std::vector<std::int64_t>{groups, n}));

  const auto* bits = static_cast<const std::uint16_t*>(scales.data());
  std::size_t mismatches = 0;
  for (std::int64_t i = 0; i < n * groups; ++i) {
    const float expected = bf16_bits_to_float(
        float_to_bf16_bits(f16_bits_to_float(bits[marlin_layout::scale_source(i, n, groups)])));
    mismatches += expected != reference.value().values[static_cast<std::size_t>(i)] ? 1 : 0;
  }
  EXPECT_EQ(mismatches, 0u);
}

INSTANTIATE_TEST_SUITE_P(Layers, MarlinScalesReference, ::testing::Values(kDownProj, kGateProj));

} // namespace
} // namespace cookillm
