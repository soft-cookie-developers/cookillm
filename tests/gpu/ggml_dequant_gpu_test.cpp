// dequantize_ggml on the GPU against the host, on real rows of every block type in the GGUF
// checkpoint. Built only with COOKILLM_GPU_TESTS and labelled "gpu"; needs COOKILLM_GGUF_PATH and
// COOKILLM_REF_DIR in host.env and references from tools/ref/make_refs.sh.

#include "core/cuda_backend.hpp"
#include "core/device_arena.hpp"
#include "core/half.hpp"
#include "core/host_backend.hpp"
#include "kernels/dequant.hpp"
#include "support/gguf_refs.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

// llama.cpp's CUDA kernels round Q4_K and Q5_K's d * q - m once, as a fused multiply-add, where
// ggml's CPU code (and so the host kernel) rounds the product first. For those two types the
// expected values are computed here from the raw blocks with std::fma; every other type must equal
// the host bit for bit.
std::pair<std::uint8_t, std::uint8_t> scale_min_k4(int j, const std::uint8_t* q) {
  if (j < 4) {
    return {static_cast<std::uint8_t>(q[j] & 63), static_cast<std::uint8_t>(q[j + 4] & 63)};
  }
  return {static_cast<std::uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4)),
          static_cast<std::uint8_t>((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4))};
}

// Q4_K: d, dmin (binary16), 12 bytes of scales, 128 bytes of quants. Q5_K adds 32 bytes of high
// bits before the quants.
std::vector<float> fused_k_quants(const std::vector<std::uint8_t>& blocks, GgmlType type) {
  const bool five = type == GgmlType::kQ5_K;
  const std::size_t block_bytes = five ? 176 : 144;
  std::vector<float> out;
  for (std::size_t b = 0; b < blocks.size(); b += block_bytes) {
    const std::uint8_t* x = blocks.data() + b;
    std::uint16_t bits[2];
    std::memcpy(bits, x, 4);
    const float d = f16_bits_to_float(bits[0]);
    const float dmin = f16_bits_to_float(bits[1]);
    const std::uint8_t* scales = x + 4;
    const std::uint8_t* qh = x + 16;
    const std::uint8_t* qs = x + (five ? 48 : 16);
    for (int group = 0; group < 4; ++group) {
      for (int half = 0; half < 2; ++half) {
        const auto [sc, m] = scale_min_k4(2 * group + half, scales);
        const float d1 = d * sc;
        const float m1 = dmin * m;
        for (int l = 0; l < 32; ++l) {
          int q = half == 0 ? qs[32 * group + l] & 0xF : qs[32 * group + l] >> 4;
          if (five && (qh[l] >> (2 * group + half) & 1)) {
            q += 16;
          }
          out.push_back(std::fma(d1, static_cast<float>(q), -m1));
        }
      }
    }
  }
  return out;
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

    if (ref.type == GgmlType::kQ4_K || ref.type == GgmlType::kQ5_K) {
      expected = fused_k_quants(ref.blocks, ref.type);
    }
    ASSERT_EQ(got.size(), expected.size());
    std::size_t differ = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
      differ += std::memcmp(&got[i], &expected[i], sizeof(float)) != 0 ? 1 : 0;
    }
    EXPECT_EQ(differ, 0u) << "of " << got.size();
    arena.reset();
  }
}

} // namespace
} // namespace cookillm
