// The q4_0 cache steps on the host backend against direct statements of what llama.cpp computes
// with -ctk q4_0 -ctv q4_0: the Walsh-Hadamard matrix ggml_gen_hadamard builds, scaled to be
// orthonormal, and quantize_row_q4_0_ref's rounding.

#include "core/half.hpp"
#include "core/host_backend.hpp"
#include "kernels/attention_f16kv.hpp"
#include "kernels/kv_q4_0.hpp"
#include "kernels/q4_0.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

template <typename T> TensorView view(std::vector<T>& data, DType dtype, Dims shape) {
  return TensorView::contiguous(data.data(), dtype, shape, Device::kHost).value();
}

std::vector<float> normal_values(std::size_t n, std::uint32_t seed, float scale) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.0f, scale);
  std::vector<float> values(n);
  for (float& v : values) {
    v = normal(rng);
  }
  return values;
}

// Entry (i, j) of the Sylvester Hadamard matrix of size n, scaled by 1 / sqrt(n).
double hadamard_entry(std::int64_t i, std::int64_t j, std::int64_t n) {
  return (__builtin_popcountll(static_cast<unsigned long long>(i & j)) % 2 == 0 ? 1.0 : -1.0) /
         std::sqrt(static_cast<double>(n));
}

// x turned in blocks of n by the matrix product, in double.
std::vector<double> turned(const std::vector<float>& x, std::int64_t n) {
  std::vector<double> y(x.size());
  for (std::size_t start = 0; start < x.size(); start += static_cast<std::size_t>(n)) {
    for (std::int64_t i = 0; i < n; ++i) {
      double sum = 0.0;
      for (std::int64_t j = 0; j < n; ++j) {
        sum += hadamard_entry(i, j, n) * x[start + static_cast<std::size_t>(j)];
      }
      y[start + static_cast<std::size_t>(i)] = sum;
    }
  }
  return y;
}

// quantize_row_q4_0_ref on one block, then dequantize_row_q4_0.
std::vector<float> q4_0_round_trip(const double* x) {
  float amax = 0.0f;
  float vmax = 0.0f;
  for (int j = 0; j < 32; ++j) {
    const auto v = static_cast<float>(x[j]);
    if (amax < std::fabs(v)) {
      amax = std::fabs(v);
      vmax = v;
    }
  }
  const float d = vmax / -8.0f;
  const float id = d != 0.0f ? 1.0f / d : 0.0f;
  const float stored = f16_bits_to_float(float_to_f16_bits(d));
  std::vector<float> out(32);
  for (int j = 0; j < 32; ++j) {
    const int q = std::min(
        15, static_cast<int>(static_cast<std::int8_t>(static_cast<float>(x[j]) * id + 8.5f)));
    out[static_cast<std::size_t>(j)] = static_cast<float>(q - 8) * stored;
  }
  return out;
}

TEST(KvQ4_0, KeyRotationBlockIsLlamaCppsChoice) {
  EXPECT_EQ(key_rotation_block(64), 64);
  EXPECT_EQ(key_rotation_block(128), 128);
  EXPECT_EQ(key_rotation_block(192), 64);
  EXPECT_EQ(key_rotation_block(256), 256);
}

TEST(KvQ4_0, RotateHeadsIsTheHadamardProduct) {
  HostBackend backend;
  for (const std::int64_t block : {std::int64_t{32}, std::int64_t{64}, std::int64_t{256}}) {
    std::vector<float> x = normal_values(2 * 3 * 256, 11, 2.0f);
    const std::vector<double> want = turned(x, block);
    ASSERT_TRUE(rotate_heads_f32(backend, view(x, DType::kF32, Dims({2, 3, 256})), block).is_ok());
    for (std::size_t i = 0; i < x.size(); ++i) {
      ASSERT_NEAR(x[i], want[i], 1e-5) << "block " << block << " at " << i;
    }
  }
}

// The cache holds each head turned (keys in one 256 block, values in 64 blocks) and rounded as
// llama.cpp rounds it; reading it back through attention over one position gives the value head
// as stored, since the softmax of a single score is 1.
TEST(KvQ4_0, CacheHoldsTurnedHeadsRoundedAsLlamaCpp) {
  HostBackend backend;
  const std::int64_t kv_heads = 2, d = 256, capacity = 4;
  std::vector<float> k = normal_values(static_cast<std::size_t>(kv_heads * d), 3, 2.0f);
  std::vector<float> v = normal_values(static_cast<std::size_t>(kv_heads * d), 4, 1.0f);
  std::vector<std::uint8_t> k_cache(static_cast<std::size_t>(capacity * kv_heads * q4_0_bytes(d)));
  std::vector<std::uint8_t> v_cache(k_cache.size());
  std::vector<std::int32_t> slots{0};
  std::vector<std::int32_t> positions{2};
  const Dims cache_shape({1, capacity, kv_heads, q4_0_bytes(d)});
  ASSERT_TRUE(write_kv_q4_0(backend, view(k_cache, DType::kU8, cache_shape),
                            view(v_cache, DType::kU8, cache_shape),
                            view(k, DType::kF32, Dims({1, kv_heads, d})),
                            view(v, DType::kF32, Dims({1, kv_heads, d})),
                            view(slots, DType::kI32, Dims({1})),
                            view(positions, DType::kI32, Dims({1})))
                  .is_ok());
  // Keys: the stored block's d and nibbles are llama.cpp's.
  const std::vector<double> k_turned = turned(k, 256);
  const std::uint8_t* row = k_cache.data() + 2 * kv_heads * q4_0_bytes(d);
  for (std::int64_t b = 0; b < kv_heads * d / 32; ++b) {
    const std::vector<float> want = q4_0_round_trip(k_turned.data() + b * 32);
    const std::uint8_t* block = row + b * kQ4_0BlockBytes;
    std::uint16_t d_bits = 0;
    std::memcpy(&d_bits, block, 2);
    for (int j = 0; j < 32; ++j) {
      const int q = (block[2 + j % 16] >> (4 * (j / 16))) & 0xF;
      ASSERT_EQ(static_cast<float>(q - 8) * f16_bits_to_float(d_bits),
                want[static_cast<std::size_t>(j)])
          << "block " << b << " value " << j;
    }
  }
  // Values, through attention: one head per kv head reads the one stored position.
  const std::vector<double> v_turned = turned(v, kValueRotationBlock);
  std::vector<float> q = normal_values(static_cast<std::size_t>(kv_heads * d), 5, 1.0f);
  std::vector<float> out(q.size());
  std::vector<std::int32_t> picks{2};
  std::vector<std::int32_t> counts{1};
  std::vector<std::uint8_t> workspace(
      static_cast<std::size_t>(attention_decode_workspace_bytes(1, kv_heads, d)));
  ASSERT_TRUE(attention_decode_q4kv(
                  backend, view(out, DType::kF32, Dims({1, kv_heads, d})),
                  view(q, DType::kF32, Dims({1, kv_heads, d})),
                  view(k_cache, DType::kU8, cache_shape), view(v_cache, DType::kU8, cache_shape),
                  view(slots, DType::kI32, Dims({1})), view(positions, DType::kI32, Dims({1})),
                  1.0f / 16.0f, view(workspace, DType::kU8, Dims({std::int64_t(workspace.size())})),
                  view(picks, DType::kI32, Dims({1, 1})), view(counts, DType::kI32, Dims({1})))
                  .is_ok());
  for (std::int64_t b = 0; b < kv_heads * d / 32; ++b) {
    const std::vector<float> want = q4_0_round_trip(v_turned.data() + b * 32);
    for (int j = 0; j < 32; ++j) {
      ASSERT_EQ(out[static_cast<std::size_t>(b * 32 + j)], want[static_cast<std::size_t>(j)])
          << "block " << b << " value " << j;
    }
  }
}

} // namespace
} // namespace cookillm
