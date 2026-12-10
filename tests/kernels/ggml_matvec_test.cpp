#include "core/half.hpp"
#include "core/host_backend.hpp"
#include "kernels/ggml_matvec.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

class GgmlMatvecTest : public ::testing::Test {
protected:
  TensorView view(void* data, DType dtype, Dims shape) {
    return TensorView::contiguous(data, dtype, shape, Device::kHost).value();
  }

  // One q8_1 block from its scale and quants (the stored sum term is not read by the products).
  static void put_q8_1(std::uint8_t* block, float d, const std::vector<int>& q) {
    const std::uint16_t ds[2] = {float_to_f16_bits(d), 0};
    std::memcpy(block, ds, sizeof(ds));
    for (std::size_t i = 0; i < 32; ++i) {
      block[4 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q[i % q.size()]));
    }
  }

  // One Q8_0 block: binary16 d, 32 int8 quants.
  static void put_q8_0(std::uint8_t* block, float d, const std::vector<int>& q) {
    const std::uint16_t bits = float_to_f16_bits(d);
    std::memcpy(block, &bits, sizeof(bits));
    for (std::size_t i = 0; i < 32; ++i) {
      block[2 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q[i % q.size()]));
    }
  }

  HostBackend backend_;
};

TEST_F(GgmlMatvecTest, QuantizesBlocksOf32) {
  // Block 0 has max |x| 127, so d = 1 and q = round(x), halves away from zero. Block 1 is all
  // zeros. Block 2 has max |x| 63.5, so d = 0.5.
  std::vector<float> x(96, 0.0f);
  x[0] = 127.0f;
  x[1] = 2.5f;
  x[2] = -2.5f;
  x[3] = 0.49f;
  x[4] = -127.0f;
  x[64] = 63.5f;
  x[65] = 1.25f;
  x[66] = -0.2f;
  std::vector<std::uint8_t> out(3 * kQ8_1BlockBytes, 0xAA);
  ASSERT_TRUE(quantize_q8_1(backend_, view(out.data(), DType::kU8, {1, 3 * kQ8_1BlockBytes}),
                            view(x.data(), DType::kF32, {1, 96}))
                  .is_ok());

  auto ds = [&](int block, int i) {
    std::uint16_t bits = 0;
    std::memcpy(&bits, out.data() + block * kQ8_1BlockBytes + 2 * i, sizeof(bits));
    return f16_bits_to_float(bits);
  };
  auto q = [&](int block, int i) {
    return static_cast<int>(static_cast<std::int8_t>(out[block * kQ8_1BlockBytes + 4 + i]));
  };
  EXPECT_EQ(ds(0, 0), 1.0f);
  EXPECT_EQ(q(0, 0), 127);
  EXPECT_EQ(q(0, 1), 3);
  EXPECT_EQ(q(0, 2), -3);
  EXPECT_EQ(q(0, 3), 0);
  EXPECT_EQ(q(0, 4), -127);
  EXPECT_EQ(ds(0, 1), 0.0f); // 127 + 3 - 3 + 0 - 127
  EXPECT_EQ(ds(1, 0), 0.0f);
  EXPECT_EQ(ds(1, 1), 0.0f);
  for (int i = 0; i < 32; ++i) {
    EXPECT_EQ(q(1, i), 0);
  }
  EXPECT_EQ(ds(2, 0), 0.5f);
  EXPECT_EQ(q(2, 0), 127);
  EXPECT_EQ(q(2, 1), 3); // 2.5 rounds away from zero
  EXPECT_EQ(q(2, 2), 0);
  EXPECT_EQ(ds(2, 1), 65.0f); // 0.5 * (127 + 3)
}

TEST_F(GgmlMatvecTest, MultipliesQ8_0RowsWithQ8_1Columns) {
  // Two weight rows of 64 values (two Q8_0 blocks each), two activation columns.
  std::vector<std::uint8_t> weights(2 * 2 * 34);
  put_q8_0(weights.data() + 0 * 34, 0.5f, {1, -2, 3});
  put_q8_0(weights.data() + 1 * 34, 2.0f, {-1});
  put_q8_0(weights.data() + 2 * 34, 1.0f, {4, 0});
  put_q8_0(weights.data() + 3 * 34, -0.25f, {8});
  std::vector<std::uint8_t> in(2 * 2 * kQ8_1BlockBytes);
  put_q8_1(in.data() + 0 * kQ8_1BlockBytes, 1.0f, {1});
  put_q8_1(in.data() + 1 * kQ8_1BlockBytes, 0.5f, {2, -2});
  put_q8_1(in.data() + 2 * kQ8_1BlockBytes, 0.25f, {-4});
  put_q8_1(in.data() + 3 * kQ8_1BlockBytes, 2.0f, {3, 1});
  std::vector<float> out(4, -1.0f);
  ASSERT_TRUE(ggml_matvec(backend_, view(out.data(), DType::kF32, {2, 2}),
                          view(weights.data(), DType::kU8, {2, 68}), GgmlType::kQ8_0,
                          view(in.data(), DType::kU8, {2, 2 * kQ8_1BlockBytes}))
                  .is_ok());

  // The same sum written out from the stored blocks, in double.
  auto expected = [&](int row, int col) {
    double total = 0.0;
    for (int b = 0; b < 2; ++b) {
      const std::uint8_t* wb = weights.data() + (row * 2 + b) * 34;
      const std::uint8_t* xb = in.data() + (col * 2 + b) * kQ8_1BlockBytes;
      std::uint16_t wd = 0;
      std::uint16_t xd = 0;
      std::memcpy(&wd, wb, 2);
      std::memcpy(&xd, xb, 2);
      long sum = 0;
      for (int i = 0; i < 32; ++i) {
        sum += static_cast<std::int8_t>(wb[2 + i]) * static_cast<std::int8_t>(xb[4 + i]);
      }
      total += static_cast<double>(f16_bits_to_float(wd)) * f16_bits_to_float(xd) * sum;
    }
    return static_cast<float>(total);
  };
  EXPECT_EQ(out[0], expected(0, 0));
  EXPECT_EQ(out[1], expected(1, 0));
  EXPECT_EQ(out[2], expected(0, 1));
  EXPECT_EQ(out[3], expected(1, 1));
  EXPECT_NE(out[0], 0.0f);
}

TEST_F(GgmlMatvecTest, ExpertsPickTheirMatrixAndActivations) {
  // Three experts of two rows of 32 values each; expert e row r has d = e + 1 and quants r + 1.
  std::vector<std::uint8_t> weights(3 * 2 * 34);
  for (int e = 0; e < 3; ++e) {
    for (int r = 0; r < 2; ++r) {
      put_q8_0(weights.data() + (e * 2 + r) * 34, static_cast<float>(e + 1), {r + 1});
    }
  }
  // Two tokens, two slots, one activation row per slot: token t slot s has d = 1 and quants
  // 10 * t + s + 1.
  std::vector<std::uint8_t> in(2 * 2 * kQ8_1BlockBytes);
  for (int t = 0; t < 2; ++t) {
    for (int s = 0; s < 2; ++s) {
      put_q8_1(in.data() + (t * 2 + s) * kQ8_1BlockBytes, 1.0f, {10 * t + s + 1});
    }
  }
  std::vector<std::int32_t> ids = {2, -1, 0, 1};
  std::vector<float> out(2 * 2 * 2, -1.0f);
  ASSERT_TRUE(ggml_matvec_experts(backend_, view(out.data(), DType::kF32, {2, 2, 2}),
                                  view(weights.data(), DType::kU8, {3, 2, 34}), GgmlType::kQ8_0,
                                  view(in.data(), DType::kU8, {2, 2, kQ8_1BlockBytes}),
                                  view(ids.data(), DType::kI32, {2, 2}))
                  .is_ok());
  // out[t][s][r] = 32 * (ids + 1) * (r + 1) * (10 t + s + 1), zero for id -1.
  const std::vector<float> expected = {
      32 * 3 * 1 * 1,  32 * 3 * 2 * 1, 0, 0, 32 * 1 * 1 * 11, 32 * 1 * 2 * 11,
      32 * 2 * 1 * 12, 32 * 2 * 2 * 12};
  EXPECT_EQ(out, expected);

  // One activation row per token, shared by both slots.
  std::vector<std::uint8_t> shared(2 * kQ8_1BlockBytes);
  put_q8_1(shared.data(), 1.0f, {1});
  put_q8_1(shared.data() + kQ8_1BlockBytes, 1.0f, {2});
  ASSERT_TRUE(ggml_matvec_experts(backend_, view(out.data(), DType::kF32, {2, 2, 2}),
                                  view(weights.data(), DType::kU8, {3, 2, 34}), GgmlType::kQ8_0,
                                  view(shared.data(), DType::kU8, {2, 1, kQ8_1BlockBytes}),
                                  view(ids.data(), DType::kI32, {2, 2}))
                  .is_ok());
  const std::vector<float> expected_shared = {
      32 * 3 * 1 * 1, 32 * 3 * 2 * 1, 0, 0, 32 * 1 * 1 * 2, 32 * 1 * 2 * 2,
      32 * 2 * 1 * 2, 32 * 2 * 2 * 2};
  EXPECT_EQ(out, expected_shared);
}

TEST_F(GgmlMatvecTest, GluIsSiluOfTheGateProductTimesTheUpProduct) {
  // Two rows of 32 values for gate and up, one activation column.
  std::vector<std::uint8_t> gate(2 * 34);
  std::vector<std::uint8_t> up(2 * 34);
  put_q8_0(gate.data(), 0.5f, {3, -1});
  put_q8_0(gate.data() + 34, 0.25f, {-6});
  put_q8_0(up.data(), 2.0f, {1, 1});
  put_q8_0(up.data() + 34, -1.0f, {4});
  std::vector<std::uint8_t> in(kQ8_1BlockBytes);
  put_q8_1(in.data(), 0.5f, {2, 3});
  const TensorView x = view(in.data(), DType::kU8, {1, kQ8_1BlockBytes});

  std::vector<float> g(2);
  std::vector<float> u(2);
  ASSERT_TRUE(ggml_matvec(backend_, view(g.data(), DType::kF32, {1, 2}),
                          view(gate.data(), DType::kU8, {2, 34}), GgmlType::kQ8_0, x)
                  .is_ok());
  ASSERT_TRUE(ggml_matvec(backend_, view(u.data(), DType::kF32, {1, 2}),
                          view(up.data(), DType::kU8, {2, 34}), GgmlType::kQ8_0, x)
                  .is_ok());
  std::vector<float> out(2, -1.0f);
  ASSERT_TRUE(ggml_matvec_glu(backend_, view(out.data(), DType::kF32, {1, 2}),
                              view(gate.data(), DType::kU8, {2, 34}),
                              view(up.data(), DType::kU8, {2, 34}), GgmlType::kQ8_0, x)
                  .is_ok());
  for (int r = 0; r < 2; ++r) {
    const double expected = u[r] * (g[r] / (1.0 + std::exp(-static_cast<double>(g[r]))));
    EXPECT_EQ(out[r], static_cast<float>(expected)) << "row " << r;
  }
  EXPECT_NE(out[0], 0.0f);

  // The expert form, with the second slot skipped.
  std::vector<std::int32_t> ids = {0, -1};
  std::vector<float> experts_out(4, -1.0f);
  ASSERT_TRUE(ggml_matvec_experts_glu(backend_, view(experts_out.data(), DType::kF32, {1, 2, 2}),
                                      view(gate.data(), DType::kU8, {1, 2, 34}),
                                      view(up.data(), DType::kU8, {1, 2, 34}), GgmlType::kQ8_0,
                                      view(in.data(), DType::kU8, {1, 1, kQ8_1BlockBytes}),
                                      view(ids.data(), DType::kI32, {1, 2}))
                  .is_ok());
  EXPECT_EQ(experts_out, (std::vector<float>{out[0], out[1], 0.0f, 0.0f}));

  // Gate and up must have one shape.
  EXPECT_FALSE(ggml_matvec_glu(backend_, view(out.data(), DType::kF32, {1, 1}),
                               view(gate.data(), DType::kU8, {1, 34}),
                               view(up.data(), DType::kU8, {2, 34}), GgmlType::kQ8_0, x)
                   .is_ok());
}

TEST_F(GgmlMatvecTest, ColumnLimitsFollowLlamaCpp) {
  EXPECT_EQ(ggml_matvec_max_cols(GgmlType::kQ4_K, 2048), 3);
  EXPECT_EQ(ggml_matvec_max_cols(GgmlType::kQ5_K, 4096), 2);
  EXPECT_EQ(ggml_matvec_max_cols(GgmlType::kQ8_0, 512), 8);
  EXPECT_EQ(ggml_matvec_max_cols(GgmlType::kIQ2_XXS, 2048), 8);
  EXPECT_EQ(ggml_matvec_experts_max_tokens(GgmlType::kIQ3_S), 6);
  EXPECT_EQ(ggml_matvec_experts_max_tokens(GgmlType::kQ4_K), 8);
}

TEST_F(GgmlMatvecTest, RejectsBadArguments) {
  std::vector<float> x(64);
  std::vector<std::uint8_t> q(2 * kQ8_1BlockBytes);
  EXPECT_FALSE(quantize_q8_1(backend_, view(q.data(), DType::kU8, {1, 2 * kQ8_1BlockBytes - 1}),
                             view(x.data(), DType::kF32, {1, 64}))
                   .is_ok());
  EXPECT_FALSE(quantize_q8_1(backend_, view(q.data(), DType::kU8, {1, kQ8_1BlockBytes}),
                             view(x.data(), DType::kF32, {2, 30}))
                   .is_ok());

  // Q4_K rows of 2048 values take at most 3 columns.
  std::vector<std::uint8_t> weights(8 * 144);
  std::vector<std::uint8_t> in(4 * 64 * kQ8_1BlockBytes);
  std::vector<float> out(4);
  EXPECT_FALSE(ggml_matvec(backend_, view(out.data(), DType::kF32, {4, 1}),
                           view(weights.data(), DType::kU8, {1, 8 * 144}), GgmlType::kQ4_K,
                           view(in.data(), DType::kU8, {4, 64 * kQ8_1BlockBytes}))
                   .is_ok());
  EXPECT_TRUE(ggml_matvec(backend_, view(out.data(), DType::kF32, {3, 1}),
                          view(weights.data(), DType::kU8, {1, 8 * 144}), GgmlType::kQ4_K,
                          view(in.data(), DType::kU8, {3, 64 * kQ8_1BlockBytes}))
                  .is_ok());
  // Activations that are not whole Q4_K blocks.
  EXPECT_FALSE(ggml_matvec(backend_, view(out.data(), DType::kF32, {1, 1}),
                           view(weights.data(), DType::kU8, {1, 144}), GgmlType::kQ4_K,
                           view(in.data(), DType::kU8, {1, 4 * kQ8_1BlockBytes}))
                   .is_ok());
  // A type without kernels.
  EXPECT_FALSE(ggml_matvec(backend_, view(out.data(), DType::kF32, {1, 1}),
                           view(weights.data(), DType::kU8, {1, 18}), GgmlType::kQ4_0,
                           view(in.data(), DType::kU8, {1, kQ8_1BlockBytes}))
                   .is_ok());

  // Expert products: n_in must divide the slots, and IQ3_S takes at most 6 tokens.
  std::vector<std::int32_t> ids(7 * 3);
  std::vector<float> expert_out(7 * 3);
  EXPECT_FALSE(ggml_matvec_experts(backend_, view(expert_out.data(), DType::kF32, {1, 3, 1}),
                                   view(weights.data(), DType::kU8, {1, 1, 34}), GgmlType::kQ8_0,
                                   view(in.data(), DType::kU8, {1, 2, kQ8_1BlockBytes}),
                                   view(ids.data(), DType::kI32, {1, 3}))
                   .is_ok());
  EXPECT_FALSE(ggml_matvec_experts(backend_, view(expert_out.data(), DType::kF32, {7, 3, 1}),
                                   view(weights.data(), DType::kU8, {1, 1, 110}), GgmlType::kIQ3_S,
                                   view(in.data(), DType::kU8, {7, 1, 8 * kQ8_1BlockBytes}),
                                   view(ids.data(), DType::kI32, {7, 3}))
                   .is_ok());
}

} // namespace
} // namespace cookillm
