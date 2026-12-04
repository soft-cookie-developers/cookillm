// dequantize_int4 on the host against compressed-tensors, on real rows of the checkpoint. Needs
// COOKILLM_MODEL_DIR and COOKILLM_REF_DIR in host.env and references from tools/ref/make_refs.sh;
// skipped otherwise.

#include "core/device_arena.hpp"
#include "core/host_backend.hpp"
#include "io/checkpoint.hpp"
#include "kernels/dequant.hpp"
#include "model/weights.hpp"
#include "support/host_env.hpp"
#include "support/npy.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

constexpr const char* kLayer = "model.language_model.layers.0.mlp.down_proj";

TEST(DequantInt4Reference, HostMatchesCompressedTensorsExactly) {
  const std::string model_dir = testing::host_env("COOKILLM_MODEL_DIR");
  const std::string ref_dir = testing::host_env("COOKILLM_REF_DIR");
  if (model_dir.empty() || ref_dir.empty()) {
    GTEST_SKIP() << "COOKILLM_MODEL_DIR or COOKILLM_REF_DIR not set in host.env";
  }
  const ShardedCheckpoint checkpoint = ShardedCheckpoint::open(model_dir).value();
  HostBackend backend;
  DeviceArena arena = DeviceArena::create(backend.allocator(), std::size_t{64} << 20).value();
  const TensorView packed =
      upload_tensor(backend, arena, checkpoint, std::string(kLayer) + ".weight_packed").value();
  const TensorView scales =
      upload_tensor(backend, arena, checkpoint, std::string(kLayer) + ".weight_scale").value();

  for (const std::int64_t begin : {std::int64_t{0}, std::int64_t{5056}}) {
    const std::string ref_path = ref_dir + "/dequant_int4/" + kLayer + ".rows" +
                                 std::to_string(begin) + "-" + std::to_string(begin + 64) + ".npy";
    if (!std::filesystem::exists(ref_path)) {
      GTEST_SKIP() << ref_path << " missing; run tools/ref/make_refs.sh";
    }
    const testing::NpyF32 reference = testing::read_npy_f32(ref_path).value();
    ASSERT_EQ(reference.shape, (std::vector<std::int64_t>{64, 17408}));

    std::vector<float> out(64 * 17408);
    const Status status = dequantize_int4(
        backend,
        TensorView::contiguous(out.data(), DType::kF32, Dims({64, 17408}), Device::kHost).value(),
        packed.narrow(0, begin, 64).value(), scales.narrow(0, begin, 64).value(), 128);
    ASSERT_TRUE(status.is_ok()) << status.to_string();

    std::size_t mismatches = 0;
    for (std::size_t i = 0; i < out.size(); ++i) {
      mismatches += out[i] != reference.values[i] ? 1 : 0;
    }
    EXPECT_EQ(mismatches, 0u) << "rows " << begin << ".." << begin + 64;
  }
}

} // namespace
} // namespace cookillm
