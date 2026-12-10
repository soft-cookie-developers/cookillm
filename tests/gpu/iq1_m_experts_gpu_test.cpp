// ggml_matmul_experts and ggml_matmul_experts_glu of IQ1_M weights on the GPU, which run
// cookiLLM's own kernel (kernels/cuda/iq1_m_experts.hpp), against a host reference with the same
// operands: the weights dequantized on the host and rounded to f16, the activations rounded to f16,
// products summed in double. The kernel sums in float, so the two agree to rounding. Random blocks
// and routing, so it needs no checkpoint. Built only with COOKILLM_GPU_TESTS and labelled "gpu".

#include "core/cuda_backend.hpp"
#include "core/device_arena.hpp"
#include "core/half.hpp"
#include "core/host_backend.hpp"
#include "kernels/dequant.hpp"
#include "kernels/ggml_matmul.hpp"
#include "kernels/ggml_matvec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

constexpr std::int64_t kBlockValues = 256;
constexpr std::int64_t kBlockBytes = 56; // qs[32], qh[16], scales[8]

float to_f16(float value) {
  return f16_bits_to_float(float_to_f16_bits(value));
}

// `count` IQ1_M blocks of random grid indices, shifts and sub-block scales, each with a binary16
// block scale in [0.002, 0.02), spread over the top 4 bits of its four 16-bit scale words.
std::vector<std::uint8_t> random_blocks(std::int64_t count, std::mt19937& rng) {
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(count * kBlockBytes));
  std::uniform_int_distribution<int> byte(0, 255);
  std::uniform_real_distribution<float> scale(0.002f, 0.02f);
  for (std::int64_t b = 0; b < count; ++b) {
    std::uint8_t* block = bytes.data() + b * kBlockBytes;
    for (int i = 0; i < 48; ++i) {
      block[i] = static_cast<std::uint8_t>(byte(rng));
    }
    const std::uint16_t d = float_to_f16_bits(scale(rng));
    for (int i = 0; i < 4; ++i) {
      const auto low = static_cast<std::uint16_t>(byte(rng) | (byte(rng) << 8)) & 0x0FFF;
      const auto word = static_cast<std::uint16_t>(low | (((d >> (4 * i)) & 0xF) << 12));
      block[48 + 2 * i] = static_cast<std::uint8_t>(word & 0xFF);
      block[48 + 2 * i + 1] = static_cast<std::uint8_t>(word >> 8);
    }
  }
  return bytes;
}

// What one test runs: tokens choose `slots` distinct experts each; `crowd` sends every token's
// first slot to expert 0, which then holds tiles of every size.
struct Case {
  std::int64_t tokens;
  std::int64_t slots;
  std::int64_t n_in;
  std::int64_t experts;
  std::int64_t rows;
  std::int64_t cols;
  bool crowd;
};

std::string describe(const Case& c) {
  return std::to_string(c.tokens) + " tokens, " + std::to_string(c.slots) + " slots, " +
         std::to_string(c.n_in) + " activation rows each, " + std::to_string(c.experts) +
         " experts of " + std::to_string(c.rows) + " rows of " + std::to_string(c.cols) +
         (c.crowd ? ", every token on expert 0" : "");
}

class Iq1mExpertsGpuTest : public ::testing::Test {
protected:
  TensorView device_view(void* data, DType dtype, const Dims& shape) {
    return TensorView::contiguous(data, dtype, shape, Device::kCuda).value();
  }

  template <typename T>
  TensorView upload(const std::vector<T>& values, DType dtype, const Dims& shape,
                    std::size_t extra = 0) {
    void* device = arena_.allocate(values.size() * sizeof(T) + extra).value();
    EXPECT_TRUE(cuda_.copy_to_device(device, values.data(), values.size() * sizeof(T)).is_ok());
    if (extra > 0) {
      EXPECT_TRUE(
          cuda_.fill_zero(static_cast<char*>(device) + values.size() * sizeof(T), extra).is_ok());
    }
    return device_view(device, dtype, shape);
  }

  TensorView workspace(std::int64_t bytes) {
    bytes = std::max<std::int64_t>(bytes, 1);
    return device_view(arena_.allocate(static_cast<std::size_t>(bytes)).value(), DType::kU8,
                       Dims({bytes}));
  }

  std::vector<float> download(const TensorView& view) {
    std::vector<float> values(static_cast<std::size_t>(view.numel()));
    EXPECT_TRUE(
        cuda_.copy_to_host(values.data(), view.data(), values.size() * sizeof(float)).is_ok());
    EXPECT_TRUE(cuda_.synchronize().is_ok());
    return values;
  }

  CudaBackend cuda_ = CudaBackend::create().value();
  DeviceArena arena_ = DeviceArena::create(cuda_.allocator(), std::size_t{512} << 20).value();
};

// Expert e's weights dequantized on the host and rounded to f16, [rows, cols].
std::vector<float> expert_weights(const std::vector<std::uint8_t>& blocks, const Case& c,
                                  std::int64_t e) {
  const std::int64_t row_bytes = c.cols / kBlockValues * kBlockBytes;
  std::vector<float> values(static_cast<std::size_t>(c.rows * c.cols));
  HostBackend host;
  EXPECT_TRUE(
      dequantize_ggml(
          host,
          TensorView::contiguous(values.data(), DType::kF32, Dims({c.rows, c.cols}), Device::kHost)
              .value(),
          TensorView::contiguous(const_cast<std::uint8_t*>(blocks.data()) + e * c.rows * row_bytes,
                                 DType::kU8, Dims({c.rows, row_bytes}), Device::kHost)
              .value(),
          GgmlType::kIQ1_M)
          .is_ok());
  for (float& v : values) {
    v = to_f16(v);
  }
  return values;
}

// Each product of the case on the host in double: value[t][s][r], and the sum of the magnitudes of
// its terms, which bounds the rounding of a float sum.
struct Reference {
  std::vector<double> value;
  std::vector<double> magnitude;
};

Reference reference(const std::vector<std::uint8_t>& blocks, const std::vector<float>& in,
                    const std::vector<std::int32_t>& ids, const Case& c) {
  Reference ref;
  const auto size = static_cast<std::size_t>(c.tokens * c.slots * c.rows);
  ref.value.assign(size, 0.0);
  ref.magnitude.assign(size, 0.0);
  std::vector<float> in16(in.size());
  std::transform(in.begin(), in.end(), in16.begin(), to_f16);
  for (std::int64_t e = 0; e < c.experts; ++e) {
    std::vector<float> w;
    for (std::int64_t t = 0; t < c.tokens; ++t) {
      for (std::int64_t s = 0; s < c.slots; ++s) {
        if (ids[static_cast<std::size_t>(t * c.slots + s)] != e) {
          continue;
        }
        if (w.empty()) {
          w = expert_weights(blocks, c, e);
        }
        const float* x = in16.data() + (t * c.n_in + s % c.n_in) * c.cols;
        for (std::int64_t r = 0; r < c.rows; ++r) {
          const float* row = w.data() + r * c.cols;
          double sum = 0.0;
          double magnitude = 0.0;
          for (std::int64_t k = 0; k < c.cols; ++k) {
            const double term = static_cast<double>(row[k]) * x[k];
            sum += term;
            magnitude += std::fabs(term);
          }
          const auto at = static_cast<std::size_t>((t * c.slots + s) * c.rows + r);
          ref.value[at] = sum;
          ref.magnitude[at] = magnitude;
        }
      }
    }
  }
  return ref;
}

TEST_F(Iq1mExpertsGpuTest, MatchesHostReference) {
  ASSERT_TRUE(ggml_matmul_experts_supports(GgmlType::kIQ1_M));
  const std::int64_t least = ggml_matvec_experts_max_tokens(GgmlType::kIQ1_M) + 1;
  const std::vector<Case> cases = {
      {least, 8, 1, 16, 512, 2048, false},
      {100, 8, 1, 64, 512, 2048, false},
      {130, 8, 8, 32, 192, 512, false},
      {150, 4, 1, 8, 256, 256, true},
  };
  std::mt19937 rng(20261210);
  for (const Case& c : cases) {
    SCOPED_TRACE(describe(c));
    const std::int64_t row_bytes = c.cols / kBlockValues * kBlockBytes;
    const std::int64_t blocks_per_matrix = c.experts * c.rows * (c.cols / kBlockValues);
    const std::vector<std::uint8_t> gate_blocks = random_blocks(blocks_per_matrix, rng);
    const std::vector<std::uint8_t> up_blocks = random_blocks(blocks_per_matrix, rng);
    std::vector<float> in(static_cast<std::size_t>(c.tokens * c.n_in * c.cols));
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (float& v : in) {
      v = normal(rng);
    }
    std::vector<std::int32_t> ids(static_cast<std::size_t>(c.tokens * c.slots));
    std::vector<std::int32_t> order(static_cast<std::size_t>(c.experts));
    std::iota(order.begin(), order.end(), 0);
    for (std::int64_t t = 0; t < c.tokens; ++t) {
      std::shuffle(order.begin(), order.end(), rng);
      if (c.crowd) {
        std::iter_swap(order.begin(), std::find(order.begin(), order.end(), 0));
      }
      std::copy_n(order.begin(), c.slots, ids.begin() + t * c.slots);
    }

    const Reference gate_ref = reference(gate_blocks, in, ids, c);
    const Reference up_ref = reference(up_blocks, in, ids, c);

    const auto padding =
        static_cast<std::size_t>(ggml_matmul_padding_bytes(GgmlType::kIQ1_M, c.cols));
    const Dims weights_shape({c.experts, c.rows, row_bytes});
    const TensorView gate = upload(gate_blocks, DType::kU8, weights_shape, padding);
    const TensorView up = upload(up_blocks, DType::kU8, weights_shape, padding);
    const TensorView in_view = upload(in, DType::kF32, Dims({c.tokens, c.n_in, c.cols}));
    const TensorView ids_view = upload(ids, DType::kI32, Dims({c.tokens, c.slots}));
    const Dims out_shape({c.tokens, c.slots, c.rows});
    const TensorView gate_out = device_view(
        arena_.allocate(static_cast<std::size_t>(out_shape.product()) * sizeof(float)).value(),
        DType::kF32, out_shape);
    const TensorView up_out = device_view(
        arena_.allocate(static_cast<std::size_t>(out_shape.product()) * sizeof(float)).value(),
        DType::kF32, out_shape);
    const TensorView glu_out = device_view(
        arena_.allocate(static_cast<std::size_t>(out_shape.product()) * sizeof(float)).value(),
        DType::kF32, out_shape);

    const std::int64_t bytes = ggml_matmul_experts_workspace_bytes(
        cuda_, GgmlType::kIQ1_M, c.tokens, c.slots, c.experts, c.rows, c.cols);
    const std::int64_t glu_bytes = ggml_matmul_experts_glu_workspace_bytes(
        cuda_, GgmlType::kIQ1_M, c.tokens, c.slots, c.experts, c.rows, c.cols);
    Status status = ggml_matmul_experts(cuda_, gate_out, gate, GgmlType::kIQ1_M, in_view, ids_view,
                                        workspace(bytes));
    ASSERT_TRUE(status.is_ok()) << status.to_string();
    status = ggml_matmul_experts(cuda_, up_out, up, GgmlType::kIQ1_M, in_view, ids_view,
                                 workspace(bytes));
    ASSERT_TRUE(status.is_ok()) << status.to_string();
    status = ggml_matmul_experts_glu(cuda_, glu_out, gate, up, GgmlType::kIQ1_M, in_view, ids_view,
                                     workspace(glu_bytes));
    ASSERT_TRUE(status.is_ok()) << status.to_string();

    const std::vector<float> gate_got = download(gate_out);
    const std::vector<float> up_got = download(up_out);
    const std::vector<float> glu_got = download(glu_out);

    // A float sum of k terms is within k * 2^-24 of their magnitude; 1e-5 of it is far below any
    // wrong weight, token or slot and far above the rounding of 2048 terms in practice.
    std::size_t off = 0;
    std::size_t glu_off = 0;
    for (std::size_t i = 0; i < gate_got.size(); ++i) {
      const double gate_tolerance = 1e-5 * gate_ref.magnitude[i] + 1e-9;
      const double up_tolerance = 1e-5 * up_ref.magnitude[i] + 1e-9;
      off += std::fabs(gate_got[i] - gate_ref.value[i]) > gate_tolerance ? 1 : 0;
      off += std::fabs(up_got[i] - up_ref.value[i]) > up_tolerance ? 1 : 0;
      // The fused pass sums the same terms in the same order as the separate ones.
      const float g = gate_got[i];
      const float expected = g / (1.0f + std::exp(-g)) * up_got[i];
      glu_off += std::fabs(glu_got[i] - expected) > 1e-6f * std::fabs(expected) + 1e-12f ? 1 : 0;
    }
    EXPECT_EQ(off, 0u) << "of " << 2 * gate_got.size();
    EXPECT_EQ(glu_off, 0u) << "of " << glu_got.size();
    arena_.reset();
  }
}

} // namespace
} // namespace cookillm
