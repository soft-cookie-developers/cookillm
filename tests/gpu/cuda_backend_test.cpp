// Tests that run on the GPU. Built only with COOKILLM_GPU_TESTS (the gpu preset) and labelled
// "gpu", because the GPU is normally busy serving: run them only in an agreed window.

#include "core/cuda_backend.hpp"
#include "core/cuda_check.hpp"
#include "core/device_arena.hpp"
#include "core/host_backend.hpp"
#include "io/checkpoint.hpp"
#include "kernels/dequant.hpp"
#include "model/weights.hpp"
#include "support/host_env.hpp"
#include "support/npy.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

constexpr const char* kLayer = "model.language_model.layers.0.mlp.down_proj";
constexpr std::int64_t kRows = 5120;
constexpr std::int64_t kCols = 17408;

TEST(CudaBackend, RoundTripsBytesThroughAnArena) {
  CudaBackend backend = CudaBackend::create().value();
  DeviceArena arena = DeviceArena::create(backend.allocator(), std::size_t{1} << 20).value();
  EXPECT_EQ(arena.device(), Device::kCuda);

  std::vector<std::uint8_t> source(100000);
  std::iota(source.begin(), source.end(), std::uint8_t{7});
  void* device = arena.allocate(source.size()).value();
  std::vector<std::uint8_t> back(source.size());
  ASSERT_TRUE(backend.copy_to_device(device, source.data(), source.size()).is_ok());
  ASSERT_TRUE(backend.copy_to_host(back.data(), device, back.size()).is_ok());
  ASSERT_TRUE(backend.synchronize().is_ok());
  EXPECT_EQ(back, source);

  // Zeroing a range in the middle leaves the bytes around it.
  ASSERT_TRUE(backend.fill_zero(static_cast<std::uint8_t*>(device) + 10, 1000).is_ok());
  ASSERT_TRUE(backend.copy_to_host(back.data(), device, back.size()).is_ok());
  ASSERT_TRUE(backend.synchronize().is_ok());
  std::fill(source.begin() + 10, source.begin() + 1010, std::uint8_t{0});
  EXPECT_EQ(back, source);
}

// An allocation shows in the free memory the device reports.
TEST(CudaBackend, ReportsFreeMemory) {
  CudaBackend backend = CudaBackend::create().value();
  const std::size_t before = backend.free_memory().value().value();
  DeviceArena arena = DeviceArena::create(backend.allocator(), std::size_t{256} << 20).value();
  const std::size_t after = backend.free_memory().value().value();
  EXPECT_GE(before - after, std::size_t{256} << 20);
}

// Tests in the CudaApiErrors suite make a CUDA API call fail on purpose. tools/gpu/memcheck.sh runs
// them in their own compute-sanitizer pass with API error reports off, so that the error they
// expect is not counted while every other test still runs with API errors reported.
TEST(CudaBackend, ReplaysRecordedWorkOnTheMemoryItRecorded) {
  CudaBackend backend = CudaBackend::create().value();
  ASSERT_TRUE(backend.can_record());
  DeviceArena arena = DeviceArena::create(backend.allocator(), std::size_t{1} << 20).value();
  void* buffer = arena.allocate(4096).value();
  void* source = arena.allocate(16).value();
  const std::vector<std::uint8_t> marker(16, 0xab);
  ASSERT_TRUE(backend.copy_to_device(source, marker.data(), marker.size()).is_ok());
  ASSERT_TRUE(backend.synchronize().is_ok());

  // Zero the buffer, then copy the marker device to device into its start.
  std::unique_ptr<Recording> recording;
  {
    Result<std::unique_ptr<Recording>> recorded = backend.record([&]() -> Status {
      COOKILLM_RETURN_IF_ERROR(backend.fill_zero(buffer, 4096));
      return cuda_status(
          cudaMemcpyAsync(buffer, source, 16, cudaMemcpyDeviceToDevice, backend.stream()),
          "cudaMemcpyAsync", __FILE__, __LINE__);
    });
    ASSERT_TRUE(recorded.is_ok()) << recorded.status().to_string();
    recording = std::move(recorded).value();
  }
  std::vector<std::uint8_t> back(4096);
  for (int run = 0; run < 2; ++run) {
    // Recording ran nothing: whatever is in the buffer stays until the replay.
    const std::vector<std::uint8_t> filler(4096, static_cast<std::uint8_t>(run + 1));
    ASSERT_TRUE(backend.copy_to_device(buffer, filler.data(), filler.size()).is_ok());
    ASSERT_TRUE(backend.synchronize().is_ok());
    ASSERT_TRUE(backend.replay(*recording).is_ok());
    ASSERT_TRUE(backend.copy_to_host(back.data(), buffer, back.size()).is_ok());
    ASSERT_TRUE(backend.synchronize().is_ok());
    EXPECT_TRUE(
        std::all_of(back.begin(), back.begin() + 16, [](std::uint8_t b) { return b == 0xab; }));
    EXPECT_TRUE(std::all_of(back.begin() + 16, back.end(), [](std::uint8_t b) { return b == 0; }));
  }
}

TEST(CudaBackend, AFailedRecordingLeavesTheStreamUsable) {
  CudaBackend backend = CudaBackend::create().value();
  const Result<std::unique_ptr<Recording>> recorded = backend.record(
      []() -> Status { return Status(StatusCode::kInvalidArgument, "refused on purpose"); });
  ASSERT_FALSE(recorded.is_ok());
  EXPECT_EQ(recorded.status().message(), "refused on purpose");
  DeviceArena arena = DeviceArena::create(backend.allocator(), std::size_t{1} << 20).value();
  void* buffer = arena.allocate(64).value();
  EXPECT_TRUE(backend.fill_zero(buffer, 64).is_ok());
  EXPECT_TRUE(backend.synchronize().is_ok());
}

TEST(CudaApiErrors, ReportsAnOversizedAllocation) {
  CudaBackend backend = CudaBackend::create().value();
  const Status status = DeviceArena::create(backend.allocator(), std::size_t{1} << 40).status();
  EXPECT_FALSE(status.is_ok());
  // The failed cudaMalloc must not be reported again by later work, such as the launch check
  // after a kernel.
  DeviceArena arena = DeviceArena::create(backend.allocator(), 4096).value();
  auto* packed = static_cast<std::uint32_t*>(arena.allocate(8).value());
  auto* scales = static_cast<std::uint16_t*>(arena.allocate(2).value());
  auto* out = static_cast<float*>(arena.allocate(64).value());
  const std::uint32_t words[2] = {0x88888888u, 0x88888888u};
  const std::uint16_t one = 0x3C00;
  ASSERT_TRUE(backend.copy_to_device(packed, words, sizeof(words)).is_ok());
  ASSERT_TRUE(backend.copy_to_device(scales, &one, sizeof(one)).is_ok());
  const Status launched = dequantize_int4(
      backend, TensorView::contiguous(out, DType::kF32, Dims({1, 16}), Device::kCuda).value(),
      TensorView::contiguous(packed, DType::kI32, Dims({1, 2}), Device::kCuda).value(),
      TensorView::contiguous(scales, DType::kF16, Dims({1, 1}), Device::kCuda).value(), 16);
  EXPECT_TRUE(launched.is_ok()) << launched.to_string();
  EXPECT_TRUE(backend.synchronize().is_ok());
}

TEST(CudaBackend, RejectsHostTensors) {
  CudaBackend backend = CudaBackend::create().value();
  std::vector<std::uint32_t> packed(2);
  std::vector<std::uint16_t> scales(1);
  std::vector<float> out(16);
  const Status status = dequantize_int4(
      backend,
      TensorView::contiguous(out.data(), DType::kF32, Dims({1, 16}), Device::kHost).value(),
      TensorView::contiguous(packed.data(), DType::kI32, Dims({1, 2}), Device::kHost).value(),
      TensorView::contiguous(scales.data(), DType::kF16, Dims({1, 1}), Device::kHost).value(), 16);
  EXPECT_EQ(status.message(), "out is on host but the backend runs on cuda");
}

class RealLayerTest : public ::testing::Test {
protected:
  void SetUp() override {
    model_dir_ = testing::host_env("COOKILLM_MODEL_DIR");
    ref_dir_ = testing::host_env("COOKILLM_REF_DIR");
    if (model_dir_.empty()) {
      GTEST_SKIP() << "COOKILLM_MODEL_DIR not set in host.env";
    }
    checkpoint_ = ShardedCheckpoint::open(model_dir_).value();
  }

  std::string model_dir_;
  std::string ref_dir_;
  ShardedCheckpoint checkpoint_;
};

// Uploads a whole int4 linear, dequantizes all of it on the GPU and on the host from the mapped
// checkpoint, and requires the two to agree bit for bit.
TEST_F(RealLayerTest, UploadedLayerDequantizesExactlyLikeTheHost) {
  CudaBackend cuda = CudaBackend::create().value();
  DeviceArena device_arena = DeviceArena::create(cuda.allocator(), std::size_t{512} << 20).value();
  const TensorView packed =
      upload_tensor(cuda, device_arena, checkpoint_, std::string(kLayer) + ".weight_packed")
          .value();
  const TensorView scales =
      upload_tensor(cuda, device_arena, checkpoint_, std::string(kLayer) + ".weight_scale").value();
  ASSERT_EQ(packed.shape(), Dims({kRows, kCols / 8}));

  const std::size_t out_bytes = static_cast<std::size_t>(kRows * kCols) * sizeof(float);
  void* out_device = device_arena.allocate(out_bytes).value();
  const TensorView out =
      TensorView::contiguous(out_device, DType::kF32, Dims({kRows, kCols}), Device::kCuda).value();
  ASSERT_TRUE(dequantize_int4(cuda, out, packed, scales, 128).is_ok());
  std::vector<float> gpu(static_cast<std::size_t>(kRows * kCols));
  ASSERT_TRUE(cuda.copy_to_host(gpu.data(), out_device, out_bytes).is_ok());
  ASSERT_TRUE(cuda.synchronize().is_ok());

  HostBackend host;
  DeviceArena host_arena = DeviceArena::create(host.allocator(), std::size_t{64} << 20).value();
  std::vector<float> expected(gpu.size());
  ASSERT_TRUE(
      dequantize_int4(
          host,
          TensorView::contiguous(expected.data(), DType::kF32, Dims({kRows, kCols}), Device::kHost)
              .value(),
          upload_tensor(host, host_arena, checkpoint_, std::string(kLayer) + ".weight_packed")
              .value(),
          upload_tensor(host, host_arena, checkpoint_, std::string(kLayer) + ".weight_scale")
              .value(),
          128)
          .is_ok());
  EXPECT_EQ(std::memcmp(gpu.data(), expected.data(), out_bytes), 0);

  // And against compressed-tensors on the rows the references cover.
  for (const std::int64_t begin : {std::int64_t{0}, std::int64_t{5056}}) {
    const std::string ref_path = ref_dir_ + "/dequant_int4/" + kLayer + ".rows" +
                                 std::to_string(begin) + "-" + std::to_string(begin + 64) + ".npy";
    if (ref_dir_.empty() || !std::filesystem::exists(ref_path)) {
      GTEST_SKIP() << "references missing; run tools/ref/make_refs.sh";
    }
    const testing::NpyF32 reference = testing::read_npy_f32(ref_path).value();
    EXPECT_EQ(std::memcmp(gpu.data() + begin * kCols, reference.values.data(),
                          reference.values.size() * sizeof(float)),
              0)
        << "rows " << begin << ".." << begin + 64;
  }
}

} // namespace
} // namespace cookillm
