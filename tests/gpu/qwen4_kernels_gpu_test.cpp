// The float32 kernels of the Qwen4 decode path on the GPU against the host kernels, which
// tests/kernels/qwen4_kernels_test.cpp checks against direct statements of ggml's computation.
// Inputs are random at Qwen4's own shapes. Results that involve no sum (copies, the f16 cache
// writes, the expert choice) must be equal; sums run in another order on the GPU and transcendental
// functions differ by an ulp or two, so the rest must agree to a few float32 ulps of the largest
// magnitude per tensor. Stateful kernels run several steps on two slots, so the carried state is
// compared too. Built only with COOKILLM_GPU_TESTS and labelled "gpu".

#include "core/cuda_backend.hpp"
#include "core/device_arena.hpp"
#include "core/half.hpp"
#include "core/host_backend.hpp"
#include "kernels/attention_f16kv.hpp"
#include "kernels/embedding.hpp"
#include "kernels/f32_activation.hpp"
#include "kernels/f32_linear.hpp"
#include "kernels/f32_norm.hpp"
#include "kernels/f32_norm_rope.hpp"
#include "kernels/f32_rope.hpp"
#include "kernels/gated_delta_f32.hpp"
#include "kernels/ggml_matvec.hpp"
#include "kernels/hyper_connection.hpp"
#include "kernels/kv_q4_0.hpp"
#include "kernels/moe_routing.hpp"
#include "kernels/ngram_embedding.hpp"
#include "kernels/q4_0.hpp"
#include "kernels/row_gather.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

// The same tensor on both sides: a host copy the host kernels use and a device copy.
struct Buffer {
  std::vector<std::byte> host;
  void* device = nullptr;
  DType dtype = DType::kF32;
  Dims shape;
};

class Qwen4KernelsGpu : public ::testing::Test {
protected:
  template <typename T> Buffer make(DType dtype, Dims shape, const std::vector<T>& values) {
    Buffer b;
    b.dtype = dtype;
    b.shape = shape;
    b.host.resize(values.size() * sizeof(T));
    std::memcpy(b.host.data(), values.data(), b.host.size());
    b.device = arena_.allocate(b.host.size()).value();
    EXPECT_TRUE(gpu_.copy_to_device(b.device, b.host.data(), b.host.size()).is_ok());
    EXPECT_TRUE(gpu_.synchronize().is_ok());
    return b;
  }

  Buffer random(Dims shape, std::uint32_t seed, float scale = 1.0f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, scale);
    std::vector<float> values(static_cast<std::size_t>(shape.product()));
    for (float& v : values) {
      v = normal(rng);
    }
    return make(DType::kF32, shape, values);
  }

  Buffer zeros(Dims shape) {
    return make(DType::kF32, shape, std::vector<float>(static_cast<std::size_t>(shape.product())));
  }

  Buffer bytes(std::int64_t count) {
    return make(DType::kU8, Dims({count}),
                std::vector<std::uint8_t>(static_cast<std::size_t>(count)));
  }

  Buffer ints(std::vector<std::int32_t> values) {
    const auto n = static_cast<std::int64_t>(values.size());
    return make(DType::kI32, Dims({n}), values);
  }

  TensorView host(Buffer& b) {
    return TensorView::contiguous(b.host.data(), b.dtype, b.shape, Device::kHost).value();
  }

  TensorView device(Buffer& b) {
    return TensorView::contiguous(b.device, b.dtype, b.shape, Device::kCuda).value();
  }

  // Strided views of `b` on both sides, `offset` elements in.
  TensorView host_strided(Buffer& b, std::int64_t offset, Dims shape, Dims strides) {
    return TensorView::strided(b.host.data() + offset * 4, b.dtype, shape, strides, Device::kHost)
        .value();
  }
  TensorView device_strided(Buffer& b, std::int64_t offset, Dims shape, Dims strides) {
    return TensorView::strided(static_cast<std::byte*>(b.device) + offset * 4, b.dtype, shape,
                               strides, Device::kCuda)
        .value();
  }

  template <typename T> std::vector<T> host_values(const Buffer& b) {
    std::vector<T> values(b.host.size() / sizeof(T));
    std::memcpy(values.data(), b.host.data(), b.host.size());
    return values;
  }

  template <typename T> std::vector<T> device_values(const Buffer& b) {
    std::vector<T> values(b.host.size() / sizeof(T));
    EXPECT_TRUE(gpu_.copy_to_host(values.data(), b.device, b.host.size()).is_ok());
    EXPECT_TRUE(gpu_.synchronize().is_ok());
    return values;
  }

  // The GPU's floats within `ulps` float32 ulps of the host's largest magnitude.
  void expect_close(const Buffer& b, float ulps = 64.0f) {
    const std::vector<float> want = host_values<float>(b);
    const std::vector<float> got = device_values<float>(b);
    float scale = 0.0f;
    for (const float w : want) {
      ASSERT_FALSE(std::isnan(w));
      scale = std::max(scale, std::abs(w));
    }
    const float tolerance = ulps * std::numeric_limits<float>::epsilon() * scale;
    for (std::size_t i = 0; i < want.size(); ++i) {
      ASSERT_NEAR(got[i], want[i], tolerance) << "at " << i << " of " << want.size();
    }
  }

  template <typename T> void expect_equal(const Buffer& b) {
    EXPECT_EQ(device_values<T>(b), host_values<T>(b));
  }

  Buffer q8_for(std::int64_t rows, std::int64_t cols) {
    const std::int64_t width = cols / 32 * kQ8_1BlockBytes;
    return make(DType::kU8, Dims({rows, width}),
                std::vector<std::uint8_t>(static_cast<std::size_t>(rows * width)));
  }

  // The q8_1 bytes a kernel wrote beside its GPU output `values`, read as [rows, cols], are the
  // bytes quantize_q8_1 makes of that output on the GPU.
  void expect_quantized_output(const Buffer& q8, const Buffer& values, std::int64_t rows,
                               std::int64_t cols) {
    Buffer want = q8_for(rows, cols);
    const TensorView flat =
        TensorView::contiguous(values.device, DType::kF32, Dims({rows, cols}), Device::kCuda)
            .value();
    ASSERT_TRUE(quantize_q8_1(gpu_, device(want), flat).is_ok());
    EXPECT_EQ(device_values<std::uint8_t>(q8), device_values<std::uint8_t>(want));
  }

  HostBackend cpu_;
  CudaBackend gpu_ = CudaBackend::create().value();
  DeviceArena arena_ = DeviceArena::create(gpu_.allocator(), std::size_t{512} << 20).value();
};

TEST_F(Qwen4KernelsGpu, F32LinearOverBf16AndF32Weights) {
  struct Shape {
    std::int64_t n, rows, cols;
  };
  // Qwen4's products: the mixer down projection (rows shared by four warps), the router, the
  // shared expert's one-row gate, the mixer up projection (a warp per row); then columns that rule
  // out 16-byte loads, and every activation row count up to the limit.
  const std::vector<Shape> shapes = {{2, 260, 2048}, {1, 256, 2048}, {3, 1, 2048},
                                     {2, 8192, 256}, {5, 33, 37},    {8, 70, 1024},
                                     {4, 17, 520},   {6, 9, 2048},   {7, 5, 64}};
  std::uint32_t seed = 1;
  for (const Shape& shape : shapes) {
    SCOPED_TRACE(::testing::Message()
                 << shape.n << " x [" << shape.rows << ", " << shape.cols << "]");
    Buffer in = random({shape.n, shape.cols}, seed++);
    std::mt19937 rng(seed++);
    std::normal_distribution<float> normal(0.0f, 0.05f);
    std::vector<std::uint16_t> bits(static_cast<std::size_t>(shape.rows * shape.cols));
    for (std::uint16_t& b : bits) {
      b = float_to_bf16_bits(normal(rng));
    }
    Buffer bf16 = make(DType::kBF16, {shape.rows, shape.cols}, bits);
    Buffer f32 = random({shape.rows, shape.cols}, seed++, 0.05f);
    for (Buffer* weight : {&bf16, &f32}) {
      Buffer out = zeros({shape.n, shape.rows});
      ASSERT_TRUE(f32_linear(cpu_, host(out), host(in), host(*weight)).is_ok());
      ASSERT_TRUE(f32_linear(gpu_, device(out), device(in), device(*weight)).is_ok());
      expect_close(out);
    }
  }
}

TEST_F(Qwen4KernelsGpu, RmsNormsOnWholeAndStridedRows) {
  // The hyper-connection norm: four streams, one weight each.
  Buffer streams = random({2, 4, 2048}, 4, 3.0f);
  Buffer weight = random({4, 2048}, 5);
  Buffer out = zeros({2, 4, 2048});
  ASSERT_TRUE(rms_norm_f32(cpu_, host(out), host(streams), host(weight), 1e-6f).is_ok());
  ASSERT_TRUE(rms_norm_f32(gpu_, device(out), device(streams), device(weight), 1e-6f).is_ok());
  expect_close(out);

  // The attention query norm: heads of 256 every 512 values of the q and gate projection.
  Buffer qg = random({2, 8192}, 6);
  Buffer head_weight = random({1, 256}, 7);
  Buffer q = zeros({2, 16, 256});
  ASSERT_TRUE(rms_norm_f32(cpu_, host(q), host_strided(qg, 0, {2, 16, 256}, {8192, 512, 1}),
                           host(head_weight), 1e-6f)
                  .is_ok());
  ASSERT_TRUE(rms_norm_f32(gpu_, device(q), device_strided(qg, 0, {2, 16, 256}, {8192, 512, 1}),
                           device(head_weight), 1e-6f)
                  .is_ok());
  expect_close(q);

  // The DeltaNet output norm, gated by z from the far end of the projection.
  Buffer core = random({2, 32, 128}, 8);
  Buffer qkvz = random({2, 12288}, 9);
  Buffer norm = random({128}, 10);
  Buffer gated = zeros({2, 32, 128});
  ASSERT_TRUE(rms_norm_sigmoid_gated_f32(cpu_, host(gated), host(core),
                                         host_strided(qkvz, 8192, {2, 32, 128}, {12288, 128, 1}),
                                         host(norm), 1e-6f)
                  .is_ok());
  ASSERT_TRUE(rms_norm_sigmoid_gated_f32(gpu_, device(gated), device(core),
                                         device_strided(qkvz, 8192, {2, 32, 128}, {12288, 128, 1}),
                                         device(norm), 1e-6f)
                  .is_ok());
  expect_close(gated);
}

TEST_F(Qwen4KernelsGpu, Activations) {
  Buffer gate = random({16, 512}, 11, 3.0f);
  Buffer up = random({16, 512}, 12);
  Buffer out = zeros({16, 512});
  ASSERT_TRUE(swiglu_f32(cpu_, host(out), host(gate), host(up)).is_ok());
  ASSERT_TRUE(swiglu_f32(gpu_, device(out), device(gate), device(up)).is_ok());
  expect_close(out, 4.0f);

  Buffer x = random({2, 16, 256}, 13);
  Buffer qg = random({2, 8192}, 14, 3.0f);
  Buffer gated = zeros({2, 16, 256});
  ASSERT_TRUE(sigmoid_mul_f32(cpu_, host(gated), host(x),
                              host_strided(qg, 256, {2, 16, 256}, {8192, 512, 1}))
                  .is_ok());
  ASSERT_TRUE(sigmoid_mul_f32(gpu_, device(gated), device(x),
                              device_strided(qg, 256, {2, 16, 256}, {8192, 512, 1}))
                  .is_ok());
  expect_close(gated, 4.0f);
}

TEST_F(Qwen4KernelsGpu, HyperConnectionSteps) {
  const std::int64_t n = 2, hc = 4, dim = 2048, low_rank = 256;
  Buffer x = random({n, dim}, 15);
  Buffer res = zeros({n, hc, dim});
  ASSERT_TRUE(hc_expand(cpu_, host(res), host(x)).is_ok());
  ASSERT_TRUE(hc_expand(gpu_, device(res), device(x)).is_ok());
  expect_equal<float>(res);

  Buffer paired = zeros({n, hc, 2 * dim});
  ASSERT_TRUE(hc_pair(cpu_, host(paired), host(x), host(res)).is_ok());
  ASSERT_TRUE(hc_pair(gpu_, device(paired), device(x), device(res)).is_ok());
  expect_equal<float>(paired);

  Buffer proj = random({n, low_rank + hc}, 16, 4.0f);
  Buffer lo = zeros({n, low_rank});
  Buffer inject = zeros({n, hc});
  ASSERT_TRUE(hc_low_rank(cpu_, host(lo), host(inject), host(proj), hc).is_ok());
  ASSERT_TRUE(hc_low_rank(gpu_, device(lo), device(inject), device(proj), hc).is_ok());
  expect_close(lo, 4.0f);
  expect_close(inject, 1.0f);

  Buffer gate = random({n, hc, dim}, 17, 2.0f);
  Buffer mixed = zeros({n, dim});
  ASSERT_TRUE(hc_mix(cpu_, host(mixed), host(res), host(gate)).is_ok());
  ASSERT_TRUE(hc_mix(gpu_, device(mixed), device(res), device(gate)).is_ok());
  expect_close(mixed, 8.0f);

  Buffer block = random({n, dim}, 18);
  ASSERT_TRUE(hc_combine(cpu_, host(res), host(block), host(inject)).is_ok());
  ASSERT_TRUE(hc_combine(gpu_, device(res), device(block), device(inject)).is_ok());
  expect_close(res, 4.0f);
}

// The kernels that quantize what they produce, a mixer's norm, low-rank activation and mix, give
// the q8_1 bytes of the separate quantize_q8_1 kernel. That kernel is built with -use_fast_math and
// these are not, so blocks of zeros, of subnormal values and of values whose scale is subnormal
// check that the quantization does not depend on the flag.
TEST_F(Qwen4KernelsGpu, KernelsThatQuantizeTheirOutputMatchQuantizeQ81) {
  const std::int64_t n = 2, hc = 4, dim = 2048, low_rank = 256;
  Buffer streams = random({n, hc, dim}, 70);
  std::vector<float> weights(static_cast<std::size_t>(hc * dim));
  std::mt19937 rng(71);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  for (std::size_t i = 0; i < weights.size(); ++i) {
    const std::size_t block = i / 32;
    const float tiny = block % 3 == 0 ? 0.0f : (block % 3 == 1 ? 1.0e-40f : 1.0e-37f);
    weights[i] = block < 24 ? tiny * normal(rng) : normal(rng);
  }
  Buffer norm = make(DType::kF32, Dims({hc, dim}), weights);
  Buffer xn = zeros({n, hc, dim});
  Buffer xn_q8 = q8_for(n, hc * dim);
  ASSERT_TRUE(rms_norm_f32(gpu_, device(xn), device(streams), device(norm), 1.0e-6f, device(xn_q8))
                  .is_ok());
  expect_quantized_output(xn_q8, xn, n, hc * dim);

  Buffer proj = random({n, low_rank + hc}, 72, 4.0f);
  Buffer lo = zeros({n, low_rank});
  Buffer inject = zeros({n, hc});
  Buffer lo_q8 = q8_for(n, low_rank);
  ASSERT_TRUE(
      hc_low_rank(gpu_, device(lo), device(inject), device(proj), hc, device(lo_q8)).is_ok());
  expect_quantized_output(lo_q8, lo, n, low_rank);
  Buffer inject_alone = zeros({n, hc});
  Buffer lo_alone = zeros({n, low_rank});
  ASSERT_TRUE(hc_low_rank(gpu_, device(lo_alone), device(inject_alone), device(proj), hc).is_ok());
  EXPECT_EQ(device_values<float>(lo), device_values<float>(lo_alone));
  EXPECT_EQ(device_values<float>(inject), device_values<float>(inject_alone));

  Buffer gate = random({n, hc, dim}, 73, 2.0f);
  Buffer mixed = zeros({n, dim});
  Buffer mixed_q8 = q8_for(n, dim);
  ASSERT_TRUE(hc_mix(gpu_, device(mixed), device(xn), device(gate), device(mixed_q8)).is_ok());
  expect_quantized_output(mixed_q8, mixed, n, dim);
}

// The residual update fused with the next norm gives the bits of the two kernels it replaces.
TEST_F(Qwen4KernelsGpu, CombineNormEqualsCombineThenNorm) {
  const std::int64_t n = 2, hc = 4, dim = 2048;
  Buffer res = random({n, hc, dim}, 80);
  Buffer res_apart = make(DType::kF32, Dims({n, hc, dim}), host_values<float>(res));
  Buffer block = random({n, dim}, 81);
  Buffer inject = random({n, hc}, 82, 2.0f);
  Buffer weight = random({hc, dim}, 83);
  Buffer xn = zeros({n, hc, dim});
  Buffer xn_apart = zeros({n, hc, dim});
  Buffer q8 = q8_for(n, hc * dim);
  Buffer q8_apart = q8_for(n, hc * dim);
  ASSERT_TRUE(hc_combine_norm(gpu_, device(res), device(block), device(inject), device(xn),
                              device(weight), 1.0e-6f, device(q8))
                  .is_ok());
  ASSERT_TRUE(hc_combine(gpu_, device(res_apart), device(block), device(inject)).is_ok());
  ASSERT_TRUE(rms_norm_f32(gpu_, device(xn_apart), device(res_apart), device(weight), 1.0e-6f,
                           device(q8_apart))
                  .is_ok());
  EXPECT_EQ(device_values<float>(res), device_values<float>(res_apart));
  EXPECT_EQ(device_values<float>(xn), device_values<float>(xn_apart));
  EXPECT_EQ(device_values<std::uint8_t>(q8), device_values<std::uint8_t>(q8_apart));
}

TEST_F(Qwen4KernelsGpu, MoeRoutingAndCombine) {
  const std::int64_t n = 3, experts = 256, k = 8, dim = 2048;
  std::mt19937 rng(19);
  std::normal_distribution<float> normal(0.0f, 2.0f);
  std::vector<float> logits(static_cast<std::size_t>(n * experts));
  for (float& v : logits) {
    v = normal(rng);
  }
  // Ties inside the top 8 of row 1, and a row of equal logits.
  logits[experts + 10] = logits[experts + 200] = 9.0f;
  std::fill(logits.begin() + 2 * experts, logits.end(), 0.5f);
  Buffer l = make(DType::kF32, {n, experts}, logits);
  Buffer ids = make(DType::kI32, {n, k}, std::vector<std::int32_t>(n * k, -1));
  Buffer weights = zeros({n, k});
  ASSERT_TRUE(moe_route(cpu_, host(ids), host(weights), host(l)).is_ok());
  ASSERT_TRUE(moe_route(gpu_, device(ids), device(weights), device(l)).is_ok());
  expect_equal<std::int32_t>(ids);
  expect_close(weights, 4.0f);

  Buffer outs = random({n, k, dim}, 20);
  Buffer shared = random({n, dim}, 21);
  Buffer shared_logit = random({n, 1}, 22);
  Buffer out = zeros({n, dim});
  ASSERT_TRUE(
      moe_combine(cpu_, host(out), host(outs), host(weights), host(shared), host(shared_logit))
          .is_ok());
  ASSERT_TRUE(moe_combine(gpu_, device(out), device(outs), device(weights), device(shared),
                          device(shared_logit))
                  .is_ok());
  expect_close(out, 8.0f);
}

TEST_F(Qwen4KernelsGpu, DeltaNetConvolutionAndStateOverSteps) {
  const std::int64_t key_heads = 16, value_heads = 32, d = 128, width = 4;
  const std::int64_t channels = 2 * key_heads * d + value_heads * d;
  Buffer conv_weight = random({channels, width}, 23, 0.5f);
  Buffer dt_bias = random({value_heads}, 24);
  Buffer a = random({value_heads}, 25);
  Buffer conv_state = random({3, channels, width - 1}, 26);
  Buffer state = random({3, value_heads, d, d}, 27, 0.1f);
  // Two sequences in slots 2 and 0; slot 1 is not named and must not change.
  Buffer slots = ints({2, 0});
  for (std::uint32_t step = 0; step < 3; ++step) {
    Buffer qkvz = random({2, channels + value_heads * d}, 30 + step);
    const Dims in_shape({2, channels});
    const Dims in_strides({channels + value_heads * d, 1});
    Buffer convolved = zeros({2, channels});
    ASSERT_TRUE(conv1d_silu_f32(cpu_, host(convolved), host_strided(qkvz, 0, in_shape, in_strides),
                                host(conv_state), host(conv_weight), host(slots))
                    .is_ok());
    ASSERT_TRUE(conv1d_silu_f32(gpu_, device(convolved),
                                device_strided(qkvz, 0, in_shape, in_strides), device(conv_state),
                                device(conv_weight), device(slots))
                    .is_ok());
    expect_close(convolved, 16.0f);
    expect_equal<float>(conv_state);

    // Both sides step from the host's convolution, so the comparison below is of this step alone.
    ASSERT_TRUE(gpu_.copy_to_device(convolved.device, convolved.host.data(), convolved.host.size())
                    .is_ok());
    Buffer beta_alpha = random({2, 2 * value_heads}, 40 + step, 2.0f);
    Buffer out = zeros({2, value_heads, d});
    ASSERT_TRUE(gated_delta_step_f32(cpu_, host(out), host(convolved), host(beta_alpha),
                                     host(dt_bias), host(a), host(state), host(slots), key_heads,
                                     1e-6f)
                    .is_ok());
    ASSERT_TRUE(gated_delta_step_f32(gpu_, device(out), device(convolved), device(beta_alpha),
                                     device(dt_bias), device(a), device(state), device(slots),
                                     key_heads, 1e-6f)
                    .is_ok());
    expect_close(out, 64.0f);
    expect_close(state, 64.0f);
    // Carry the host state forward on both sides, so steps do not compound the rounding.
    ASSERT_TRUE(gpu_.copy_to_device(state.device, state.host.data(), state.host.size()).is_ok());
  }
}

// The fused norm and rotation give rms_norm_f32 and then rope_neox_f32's floats exactly, on heads
// read from a wider projection, with one weight for every head or one per head, and with values
// past the rotation.
TEST_F(Qwen4KernelsGpu, NormRopeEqualsNormThenRope) {
  const std::int64_t n = 3, heads = 4, dim = 128, width = 1664;
  Buffer projected = random({n, width}, 60, 3.0f);
  Buffer positions = ints({7, 2051, 150000});
  for (const std::int64_t weight_rows : {std::int64_t{1}, heads}) {
    SCOPED_TRACE("weight rows " + std::to_string(weight_rows));
    Buffer weight = random({weight_rows, dim}, 61);
    const TensorView in = device_strided(projected, 1152, {n, heads, dim}, {width, dim, 1});
    Buffer fused = zeros({n, heads, dim});
    Buffer apart = zeros({n, heads, dim});
    ASSERT_TRUE(rms_norm_rope_f32(gpu_, device(fused), in, device(weight), 1e-6f, device(positions),
                                  64, 1.0e7f)
                    .is_ok());
    ASSERT_TRUE(rms_norm_f32(gpu_, device(apart), in, device(weight), 1e-6f).is_ok());
    ASSERT_TRUE(rope_neox_f32(gpu_, device(apart), device(positions), 64, 1.0e7f).is_ok());
    EXPECT_EQ(device_values<float>(fused), device_values<float>(apart));

    // The host's rotation agrees within rounding where the angles are small enough for float
    // sin and cos to agree; NeoxRopeAtNearAndFarPositions covers the same range.
    Buffer near = ints({7, 2051, 1999});
    ASSERT_TRUE(
        rms_norm_rope_f32(gpu_, device(fused), in, device(weight), 1e-6f, device(near), 64, 1.0e7f)
            .is_ok());
    ASSERT_TRUE(rms_norm_rope_f32(cpu_, host(fused),
                                  host_strided(projected, 1152, {n, heads, dim}, {width, dim, 1}),
                                  host(weight), 1e-6f, host(near), 64, 1.0e7f)
                    .is_ok());
    expect_close(fused, 64.0f);
  }
}

TEST_F(Qwen4KernelsGpu, NeoxRopeAtNearAndFarPositions) {
  Buffer x = random({2, 16, 256}, 50);
  Buffer positions = ints({5, 2000});
  ASSERT_TRUE(rope_neox_f32(cpu_, host(x), host(positions), 64, 1.0e7f).is_ok());
  ASSERT_TRUE(rope_neox_f32(gpu_, device(x), device(positions), 64, 1.0e7f).is_ok());
  expect_close(x, 64.0f);
}

TEST_F(Qwen4KernelsGpu, AttentionOverTwoSlotsOfDifferentLengths) {
  const std::int64_t slots_count = 2, capacity = 48, heads = 16, kv_heads = 2, d = 256;
  const Dims cache_shape({slots_count, capacity, kv_heads, d});
  const std::vector<std::uint16_t> empty(static_cast<std::size_t>(cache_shape.product()), 0);
  Buffer k_cache = make(DType::kF16, cache_shape, empty);
  Buffer v_cache = make(DType::kF16, cache_shape, empty);
  Buffer slots = ints({1, 0});
  // Slot 1 runs 40 steps; slot 0 starts 7 steps later.
  for (std::int32_t step = 0; step < 40; ++step) {
    const std::int32_t second = std::max(0, step - 7);
    Buffer positions = ints({step, second});
    // k whole, v two heads of a wider projection.
    Buffer k = random({2, kv_heads, d}, 100 + step, 2.0f);
    Buffer projected = random({2, 3 * kv_heads * d}, 200 + step);
    const Dims v_shape({2, kv_heads, d});
    const Dims v_strides({3 * kv_heads * d, d, 1});
    ASSERT_TRUE(write_kv_f16(cpu_, host(k_cache), host(v_cache), host(k),
                             host_strided(projected, kv_heads * d, v_shape, v_strides), host(slots),
                             host(positions))
                    .is_ok());
    ASSERT_TRUE(write_kv_f16(gpu_, device(k_cache), device(v_cache), device(k),
                             device_strided(projected, kv_heads * d, v_shape, v_strides),
                             device(slots), device(positions))
                    .is_ok());
    if (step % 13 != 12) {
      continue;
    }
    expect_equal<std::uint16_t>(k_cache);
    expect_equal<std::uint16_t>(v_cache);
    Buffer q = random({2, heads, d}, 300 + step, 2.0f);
    Buffer out = zeros({2, heads, d});
    Buffer workspace = bytes(attention_decode_workspace_bytes(2, heads, d));
    ASSERT_TRUE(attention_decode_f16kv(cpu_, host(out), host(q), host(k_cache), host(v_cache),
                                       host(slots), host(positions), 1.0f / 16.0f, host(workspace))
                    .is_ok());
    ASSERT_TRUE(attention_decode_f16kv(gpu_, device(out), device(q), device(k_cache),
                                       device(v_cache), device(slots), device(positions),
                                       1.0f / 16.0f, device(workspace))
                    .is_ok());
    expect_close(out, 64.0f);
  }
}

// The q4_0 cache: the turned and rounded heads must be the host's bytes, and attention over them
// the host's within a few ulps, as for the f16 cache.
TEST_F(Qwen4KernelsGpu, Q4CacheAttentionOverTwoSlots) {
  const std::int64_t slots_count = 2, capacity = 48, heads = 16, kv_heads = 2, d = 256;
  const Dims cache_shape({slots_count, capacity, kv_heads, q4_0_bytes(d)});
  const std::vector<std::uint8_t> empty(static_cast<std::size_t>(cache_shape.product()), 0);
  Buffer k_cache = make(DType::kU8, cache_shape, empty);
  Buffer v_cache = make(DType::kU8, cache_shape, empty);
  Buffer slots = ints({1, 0});
  for (std::int32_t step = 0; step < 40; ++step) {
    Buffer positions = ints({step, std::max(0, step - 7)});
    Buffer k = random({2, kv_heads, d}, 100 + step, 2.0f);
    Buffer projected = random({2, 3 * kv_heads * d}, 200 + step);
    const Dims v_shape({2, kv_heads, d});
    const Dims v_strides({3 * kv_heads * d, d, 1});
    ASSERT_TRUE(write_kv_q4_0(cpu_, host(k_cache), host(v_cache), host(k),
                              host_strided(projected, kv_heads * d, v_shape, v_strides),
                              host(slots), host(positions))
                    .is_ok());
    ASSERT_TRUE(write_kv_q4_0(gpu_, device(k_cache), device(v_cache), device(k),
                              device_strided(projected, kv_heads * d, v_shape, v_strides),
                              device(slots), device(positions))
                    .is_ok());
    if (step % 13 != 12) {
      continue;
    }
    expect_equal<std::uint8_t>(k_cache);
    expect_equal<std::uint8_t>(v_cache);
    Buffer q = random({2, heads, d}, 300 + step, 2.0f);
    Buffer out = zeros({2, heads, d});
    Buffer workspace = bytes(attention_decode_workspace_bytes(2, heads, d));
    ASSERT_TRUE(attention_decode_q4kv(cpu_, host(out), host(q), host(k_cache), host(v_cache),
                                      host(slots), host(positions), 1.0f / 16.0f, host(workspace))
                    .is_ok());
    ASSERT_TRUE(attention_decode_q4kv(gpu_, device(out), device(q), device(k_cache),
                                      device(v_cache), device(slots), device(positions),
                                      1.0f / 16.0f, device(workspace))
                    .is_ok());
    expect_close(out, 64.0f);
  }
}

// Turning heads in blocks of 64 and of the whole 256-value head; turning twice gives the input
// back.
TEST_F(Qwen4KernelsGpu, RotateHeadsInBlocks) {
  for (const std::int64_t block : {std::int64_t{64}, key_rotation_block(256)}) {
    Buffer x = random({3, 16, 256}, 7, 3.0f);
    const std::vector<float> before = host_values<float>(x);
    ASSERT_TRUE(rotate_heads_f32(cpu_, host(x), block).is_ok());
    ASSERT_TRUE(rotate_heads_f32(gpu_, device(x), block).is_ok());
    expect_equal<float>(x);
    ASSERT_TRUE(rotate_heads_f32(cpu_, host(x), block).is_ok());
    const std::vector<float> back = host_values<float>(x);
    for (std::size_t i = 0; i < before.size(); ++i) {
      ASSERT_NEAR(back[i], before[i], 1e-5f * 16.0f) << "at " << i;
    }
  }
}

// Contexts longer than the split count, so that every CUDA block of a row takes several
// positions and each warp of a block more than one, and contexts that leave the last ranges empty.
TEST_F(Qwen4KernelsGpu, AttentionOverLongContexts) {
  const std::int64_t capacity = 1100, heads = 16, kv_heads = 2, d = 256;
  const Dims cache_shape({1, capacity, kv_heads, d});
  const std::vector<std::uint16_t> empty(static_cast<std::size_t>(cache_shape.product()), 0);
  Buffer k_cache = make(DType::kF16, cache_shape, empty);
  Buffer v_cache = make(DType::kF16, cache_shape, empty);
  std::vector<std::int32_t> all_positions(static_cast<std::size_t>(capacity));
  for (std::int32_t p = 0; p < capacity; ++p) {
    all_positions[static_cast<std::size_t>(p)] = p;
  }
  Buffer write_slots = ints(std::vector<std::int32_t>(static_cast<std::size_t>(capacity), 0));
  Buffer write_positions = ints(all_positions);
  Buffer k = random({capacity, kv_heads, d}, 400, 2.0f);
  Buffer v = random({capacity, kv_heads, d}, 401);
  ASSERT_TRUE(write_kv_f16(cpu_, host(k_cache), host(v_cache), host(k), host(v), host(write_slots),
                           host(write_positions))
                  .is_ok());
  ASSERT_TRUE(write_kv_f16(gpu_, device(k_cache), device(v_cache), device(k), device(v),
                           device(write_slots), device(write_positions))
                  .is_ok());
  for (std::int32_t position : {33, 290, 1099}) {
    SCOPED_TRACE("position " + std::to_string(position));
    Buffer slots = ints({0});
    Buffer positions = ints({position});
    Buffer q = random({1, heads, d}, 500 + position, 2.0f);
    Buffer out = zeros({1, heads, d});
    Buffer workspace = bytes(attention_decode_workspace_bytes(1, heads, d));
    ASSERT_TRUE(attention_decode_f16kv(cpu_, host(out), host(q), host(k_cache), host(v_cache),
                                       host(slots), host(positions), 1.0f / 16.0f, host(workspace))
                    .is_ok());
    ASSERT_TRUE(attention_decode_f16kv(gpu_, device(out), device(q), device(k_cache),
                                       device(v_cache), device(slots), device(positions),
                                       1.0f / 16.0f, device(workspace))
                    .is_ok());
    expect_close(out, 64.0f);
  }
}

// A step whose rows are runs of one slot (slot 2's next three tokens, then slot 0's next two)
// leaves the same states and outputs, bit for bit, as the rows taken one step each.
TEST_F(Qwen4KernelsGpu, RunsOfOneSlotEqualTheirTokensStepByStep) {
  const std::int64_t key_heads = 16, value_heads = 32, d = 128, width = 4, n = 5;
  const std::int64_t channels = 2 * key_heads * d + value_heads * d;
  const std::vector<std::int32_t> run_slots = {2, 2, 2, 0, 0};
  Buffer slots = ints(run_slots);
  Buffer conv_weight = random({channels, width}, 123, 0.5f);
  Buffer dt_bias = random({value_heads}, 124);
  Buffer a = random({value_heads}, 125);
  Buffer conv_state = random({3, channels, width - 1}, 126);
  Buffer conv_state_steps = make(DType::kF32, conv_state.shape, host_values<float>(conv_state));
  Buffer state = random({3, value_heads, d, d}, 127, 0.1f);
  Buffer state_steps = make(DType::kF32, state.shape, host_values<float>(state));
  Buffer qkv = random({n, channels}, 128);
  Buffer beta_alpha = random({n, 2 * value_heads}, 129, 2.0f);
  Buffer convolved = zeros({n, channels});
  Buffer convolved_steps = zeros({n, channels});
  Buffer out = zeros({n, value_heads, d});
  Buffer out_steps = zeros({n, value_heads, d});

  ASSERT_TRUE(conv1d_silu_f32(gpu_, device(convolved), device(qkv), device(conv_state),
                              device(conv_weight), device(slots))
                  .is_ok());
  ASSERT_TRUE(gated_delta_step_f32(gpu_, device(out), device(convolved), device(beta_alpha),
                                   device(dt_bias), device(a), device(state), device(slots),
                                   key_heads, 1e-6f)
                  .is_ok());
  for (std::int64_t t = 0; t < n; ++t) {
    Buffer slot = ints({run_slots[static_cast<std::size_t>(t)]});
    ASSERT_TRUE(
        conv1d_silu_f32(gpu_,
                        device_strided(convolved_steps, t * channels, {1, channels}, {channels, 1}),
                        device_strided(qkv, t * channels, {1, channels}, {channels, 1}),
                        device(conv_state_steps), device(conv_weight), device(slot))
            .is_ok());
    ASSERT_TRUE(gated_delta_step_f32(
                    gpu_,
                    device_strided(out_steps, t * value_heads * d, {1, value_heads, d},
                                   {value_heads * d, d, 1}),
                    device_strided(convolved_steps, t * channels, {1, channels}, {channels, 1}),
                    device_strided(beta_alpha, t * 2 * value_heads, {1, 2 * value_heads},
                                   {2 * value_heads, 1}),
                    device(dt_bias), device(a), device(state_steps), device(slot), key_heads, 1e-6f)
                    .is_ok());
  }
  EXPECT_EQ(device_values<float>(convolved), device_values<float>(convolved_steps));
  EXPECT_EQ(device_values<float>(conv_state), device_values<float>(conv_state_steps));
  EXPECT_EQ(device_values<float>(out), device_values<float>(out_steps));
  EXPECT_EQ(device_values<float>(state), device_values<float>(state_steps));

  const std::int64_t hc_channels = 4 * 2048, dilation = 3;
  Buffer ngram_weight = random({hc_channels, width}, 130);
  Buffer ngram_state = random({3, hc_channels, (width - 1) * dilation}, 131);
  Buffer ngram_state_steps = make(DType::kF32, ngram_state.shape, host_values<float>(ngram_state));
  Buffer streams = random({n, hc_channels}, 132);
  Buffer streams_steps = make(DType::kF32, streams.shape, host_values<float>(streams));
  Buffer gated = random({n, hc_channels}, 133);
  Buffer in = random({n, hc_channels}, 134);
  ASSERT_TRUE(ngram_conv_add(gpu_, device(streams), device(gated), device(in), device(ngram_state),
                             device(ngram_weight), dilation, device(slots))
                  .is_ok());
  const Dims row({1, hc_channels});
  const Dims row_strides({hc_channels, 1});
  for (std::int64_t t = 0; t < n; ++t) {
    Buffer slot = ints({run_slots[static_cast<std::size_t>(t)]});
    ASSERT_TRUE(
        ngram_conv_add(gpu_, device_strided(streams_steps, t * hc_channels, row, row_strides),
                       device_strided(gated, t * hc_channels, row, row_strides),
                       device_strided(in, t * hc_channels, row, row_strides),
                       device(ngram_state_steps), device(ngram_weight), dilation, device(slot))
            .is_ok());
  }
  EXPECT_EQ(device_values<float>(streams), device_values<float>(streams_steps));
  EXPECT_EQ(device_values<float>(ngram_state), device_values<float>(ngram_state_steps));
}

// With a history, a step of runs of one slot writes each row's slot state just after that row:
// on the GPU bit for bit the state the rows taken one step each leave, and on the host the same
// within float32 rounding.
TEST_F(Qwen4KernelsGpu, HistoryHoldsEachRowsStateAfterIt) {
  const std::int64_t key_heads = 16, value_heads = 32, d = 128, width = 4, n = 5;
  const std::int64_t channels = 2 * key_heads * d + value_heads * d;
  const std::int64_t hc_channels = 4 * 2048, dilation = 3;
  const std::vector<std::int32_t> run_slots = {2, 2, 2, 0, 0};
  Buffer slots = ints(run_slots);
  Buffer conv_weight = random({channels, width}, 140, 0.5f);
  Buffer dt_bias = random({value_heads}, 141);
  Buffer a = random({value_heads}, 142);
  Buffer conv_state = random({3, channels, width - 1}, 143);
  Buffer state = random({3, value_heads, d, d}, 144, 0.1f);
  Buffer ngram_weight = random({hc_channels, width}, 145);
  Buffer ngram_state = random({3, hc_channels, (width - 1) * dilation}, 146);
  Buffer qkv = random({n, channels}, 147);
  Buffer beta_alpha = random({n, 2 * value_heads}, 148, 2.0f);
  Buffer streams = random({n, hc_channels}, 149);
  Buffer gated = random({n, hc_channels}, 150);
  Buffer in = random({n, hc_channels}, 151);
  // The states before the step, for the one-row steps.
  Buffer conv_steps = make(DType::kF32, conv_state.shape, host_values<float>(conv_state));
  Buffer state_steps = make(DType::kF32, state.shape, host_values<float>(state));
  Buffer ngram_steps = make(DType::kF32, ngram_state.shape, host_values<float>(ngram_state));
  Buffer streams_steps = make(DType::kF32, streams.shape, host_values<float>(streams));

  Buffer convolved = zeros({n, channels});
  Buffer out = zeros({n, value_heads, d});
  Buffer conv_history = zeros({n, channels, width - 1});
  Buffer state_history = zeros({n, value_heads, d, d});
  Buffer ngram_history = zeros({n, hc_channels, (width - 1) * dilation});
  for (Backend* backend : {static_cast<Backend*>(&cpu_), static_cast<Backend*>(&gpu_)}) {
    const auto view = [&](Buffer& b) { return backend == &gpu_ ? device(b) : host(b); };
    ASSERT_TRUE(conv1d_silu_f32(*backend, view(convolved), view(qkv), view(conv_state),
                                view(conv_weight), view(slots), view(conv_history))
                    .is_ok());
    ASSERT_TRUE(gated_delta_step_f32(*backend, view(out), view(convolved), view(beta_alpha),
                                     view(dt_bias), view(a), view(state), view(slots), key_heads,
                                     1e-6f, view(state_history))
                    .is_ok());
    ASSERT_TRUE(ngram_conv_add(*backend, view(streams), view(gated), view(in), view(ngram_state),
                               view(ngram_weight), dilation, view(slots), view(ngram_history))
                    .is_ok());
  }
  expect_close(conv_history, 4.0f);
  expect_close(state_history, 64.0f);
  expect_close(ngram_history, 4.0f);

  // Row t of a history against slot run_slots[t] of `steps` after the first t + 1 one-row steps.
  const auto expect_row = [&](const Buffer& history, const Buffer& steps, std::int64_t t) {
    const std::vector<float> rows = device_values<float>(history);
    const std::vector<float> after = device_values<float>(steps);
    const std::size_t per_slot = after.size() / 3;
    const auto slot = static_cast<std::size_t>(run_slots[static_cast<std::size_t>(t)]);
    EXPECT_TRUE(std::equal(rows.begin() + static_cast<std::ptrdiff_t>(t * per_slot),
                           rows.begin() + static_cast<std::ptrdiff_t>((t + 1) * per_slot),
                           after.begin() + static_cast<std::ptrdiff_t>(slot * per_slot)))
        << "row " << t;
  };
  Buffer convolved_step = zeros({1, channels});
  Buffer out_step = zeros({1, value_heads, d});
  const Dims row({1, hc_channels});
  const Dims row_strides({hc_channels, 1});
  for (std::int64_t t = 0; t < n; ++t) {
    Buffer slot = ints({run_slots[static_cast<std::size_t>(t)]});
    ASSERT_TRUE(conv1d_silu_f32(gpu_, device(convolved_step),
                                device_strided(qkv, t * channels, {1, channels}, {channels, 1}),
                                device(conv_steps), device(conv_weight), device(slot))
                    .is_ok());
    ASSERT_TRUE(gated_delta_step_f32(gpu_, device(out_step), device(convolved_step),
                                     device_strided(beta_alpha, t * 2 * value_heads,
                                                    {1, 2 * value_heads}, {2 * value_heads, 1}),
                                     device(dt_bias), device(a), device(state_steps), device(slot),
                                     key_heads, 1e-6f)
                    .is_ok());
    ASSERT_TRUE(ngram_conv_add(gpu_,
                               device_strided(streams_steps, t * hc_channels, row, row_strides),
                               device_strided(gated, t * hc_channels, row, row_strides),
                               device_strided(in, t * hc_channels, row, row_strides),
                               device(ngram_steps), device(ngram_weight), dilation, device(slot))
                    .is_ok());
    expect_row(conv_history, conv_steps, t);
    expect_row(state_history, state_steps, t);
    expect_row(ngram_history, ngram_steps, t);
  }
}

TEST_F(Qwen4KernelsGpu, NgramGateAndDilatedConvolutionOverSteps) {
  const std::int64_t hc = 4, dim = 2048, channels = hc * dim, width = 4, dilation = 3;
  Buffer key = random({2, hc, dim}, 60);
  Buffer query = random({2, hc, dim}, 61);
  Buffer value = random({2, dim}, 62);
  Buffer gated = zeros({2, hc, dim});
  ASSERT_TRUE(ngram_gate(cpu_, host(gated), host(key), host(query), host(value)).is_ok());
  ASSERT_TRUE(ngram_gate(gpu_, device(gated), device(key), device(query), device(value)).is_ok());
  expect_close(gated, 16.0f);

  Buffer weight = random({channels, width}, 63);
  Buffer state = random({3, channels, (width - 1) * dilation}, 64);
  Buffer slots = ints({0, 2});
  Buffer streams = random({2, channels}, 65);
  for (std::uint32_t step = 0; step < 12; ++step) {
    Buffer g = random({2, channels}, 70 + step);
    Buffer in = random({2, channels}, 90 + step);
    ASSERT_TRUE(ngram_conv_add(cpu_, host(streams), host(g), host(in), host(state), host(weight),
                               dilation, host(slots))
                    .is_ok());
    ASSERT_TRUE(ngram_conv_add(gpu_, device(streams), device(g), device(in), device(state),
                               device(weight), dilation, device(slots))
                    .is_ok());
    expect_equal<float>(state);
    expect_close(streams, 16.0f);
    ASSERT_TRUE(
        gpu_.copy_to_device(streams.device, streams.host.data(), streams.host.size()).is_ok());
  }
}

TEST_F(Qwen4KernelsGpu, Bf16EmbeddingWithAnIdOutsideTheTable) {
  const std::int64_t vocab = 1000, dim = 2048;
  std::mt19937 rng(80);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<std::uint16_t> bits(static_cast<std::size_t>(vocab * dim));
  for (std::uint16_t& b : bits) {
    b = float_to_bf16_bits(normal(rng));
  }
  Buffer table = make(DType::kBF16, {vocab, dim}, bits);
  Buffer ids = ints({999, 0, 1000, 17});
  Buffer out = zeros({4, dim});
  ASSERT_TRUE(embed_bf16_f32(cpu_, host(out), host(ids), host(table)).is_ok());
  ASSERT_TRUE(embed_bf16_f32(gpu_, device(out), device(ids), device(table)).is_ok());
  const std::vector<float> want = host_values<float>(out);
  const std::vector<float> got = device_values<float>(out);
  for (std::size_t i = 0; i < want.size(); ++i) {
    if (std::isnan(want[i])) {
      ASSERT_TRUE(std::isnan(got[i])) << i;
    } else {
      ASSERT_EQ(got[i], want[i]) << i;
    }
  }
}

// The rows the head reads: named in any order, one twice, one outside the matrix (all NaN).
TEST_F(Qwen4KernelsGpu, GatherRowsTakesTheNamedRows) {
  const std::int64_t n = 6, width = 4 * 2048;
  Buffer in = random({n, width}, 140);
  const std::vector<std::int32_t> picks = {5, 0, 5, 6, 2};
  Buffer rows = ints(picks);
  Buffer out = zeros({5, width});
  ASSERT_TRUE(gather_rows_f32(cpu_, host(out), host(in), host(rows)).is_ok());
  ASSERT_TRUE(gather_rows_f32(gpu_, device(out), device(in), device(rows)).is_ok());
  const std::vector<float> values = host_values<float>(in);
  const std::vector<float> want = host_values<float>(out);
  const std::vector<float> got = device_values<float>(out);
  for (std::int64_t i = 0; i < 5; ++i) {
    const std::int32_t row = picks[static_cast<std::size_t>(i)];
    for (std::int64_t j = 0; j < width; ++j) {
      const auto at = static_cast<std::size_t>(i * width + j);
      if (row == n) {
        ASSERT_TRUE(std::isnan(want[at]) && std::isnan(got[at])) << i << " " << j;
      } else {
        const float value = values[static_cast<std::size_t>(row * width + j)];
        ASSERT_EQ(want[at], value) << i << " " << j;
        ASSERT_EQ(got[at], value) << i << " " << j;
      }
    }
  }
}

} // namespace
} // namespace cookillm
