// ggml_matvec, ggml_matvec_experts and their SwiGLU forms on the GPU against llama.cpp's own CUDA
// kernels, bit for bit, on real rows of every block type and row length in the GGUF checkpoint.
// Built only with COOKILLM_GPU_TESTS and labelled "gpu"; needs COOKILLM_GGUF_PATH and
// COOKILLM_REF_DIR in host.env and references from tools/ref/make_mmvq_refs.sh.

#include "core/cuda_backend.hpp"
#include "core/device_arena.hpp"
#include "kernels/ggml_matvec.hpp"
#include "support/mmvq_refs.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

class GgmlMatvecGpuTest : public ::testing::Test {
protected:
  void SetUp() override {
    Result<std::vector<testing::MmvqRef>> refs = testing::load_mmvq_refs();
    if (!refs.is_ok()) {
      GTEST_SKIP() << refs.status().message();
    }
    refs_ = std::move(refs).value();
  }

  // A device copy of `bytes`.
  void* upload(const void* bytes, std::size_t size) {
    void* device = arena_.allocate(size).value();
    EXPECT_TRUE(cuda_.copy_to_device(device, bytes, size).is_ok());
    return device;
  }

  TensorView device_view(void* data, DType dtype, const Dims& shape) {
    return TensorView::contiguous(data, dtype, shape, Device::kCuda).value();
  }

  // The activations of `c` quantized to q8_1 on the device, [rows, cols / 32 * 36].
  TensorView quantized(const testing::ProductCase& c, std::int64_t rows, std::int64_t cols) {
    void* x = upload(c.x.values.data(), c.x.values.size() * sizeof(float));
    const std::int64_t q8_bytes = cols / 32 * kQ8_1BlockBytes;
    void* q = arena_.allocate(static_cast<std::size_t>(rows * q8_bytes)).value();
    const TensorView in = device_view(q, DType::kU8, Dims({rows, q8_bytes}));
    const Status status = quantize_q8_1(cuda_, in, device_view(x, DType::kF32, Dims({rows, cols})));
    EXPECT_TRUE(status.is_ok()) << status.to_string();
    return in;
  }

  // The number of floats of `out` on the device that differ in any bit from `expected`.
  std::size_t count_differences(const void* out, const std::vector<float>& expected) {
    std::vector<float> got(expected.size());
    EXPECT_TRUE(cuda_.copy_to_host(got.data(), out, got.size() * sizeof(float)).is_ok());
    EXPECT_TRUE(cuda_.synchronize().is_ok());
    std::size_t differ = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
      differ += std::memcmp(&got[i], &expected[i], sizeof(float)) != 0 ? 1 : 0;
    }
    return differ;
  }

  CudaBackend cuda_ = CudaBackend::create().value();
  DeviceArena arena_ = DeviceArena::create(cuda_.allocator(), std::size_t{64} << 20).value();
  std::vector<testing::MmvqRef> refs_;
};

TEST_F(GgmlMatvecGpuTest, MatchesLlamaCppBitForBit) {
  for (const testing::MmvqRef& ref : refs_) {
    void* weights = upload(ref.weights.data(), ref.weights.size());
    for (const testing::ProductCase& c : ref.plain) {
      SCOPED_TRACE(std::string(ggml_type_name(ref.type)) + " " + ref.tensor + ", " +
                   std::to_string(c.tokens) + " columns");
      const TensorView in = quantized(c, c.tokens, ref.cols);
      void* out = arena_.allocate(c.out.values.size() * sizeof(float)).value();
      const Status status = ggml_matvec(
          cuda_, device_view(out, DType::kF32, Dims({c.tokens, ref.rows})),
          device_view(weights, DType::kU8, Dims({ref.rows, ref.row_bytes})), ref.type, in);
      ASSERT_TRUE(status.is_ok()) << status.to_string();
      EXPECT_EQ(count_differences(out, c.out.values), 0u) << "of " << c.out.values.size();
    }
    arena_.reset();
  }
}

// Each column of a product of two to four columns equals that column taken alone, bit for bit, so
// that a speculative check of up to four tokens gives the logits single steps give. Five to eight
// columns run on two warps, as in llama.cpp, and add in another order.
TEST_F(GgmlMatvecGpuTest, EachColumnMatchesItsOneColumnProduct) {
  for (const testing::MmvqRef& ref : refs_) {
    void* weights = upload(ref.weights.data(), ref.weights.size());
    const TensorView weight_view =
        device_view(weights, DType::kU8, Dims({ref.rows, ref.row_bytes}));
    for (const testing::ProductCase& c : ref.plain) {
      if (c.tokens < 2 || c.tokens > std::min(4, ggml_matvec_max_cols(ref.type, ref.cols))) {
        continue;
      }
      SCOPED_TRACE(std::string(ggml_type_name(ref.type)) + " " + ref.tensor + ", " +
                   std::to_string(c.tokens) + " columns");
      const TensorView in = quantized(c, c.tokens, ref.cols);
      void* together = arena_.allocate(c.out.values.size() * sizeof(float)).value();
      ASSERT_TRUE(ggml_matvec(cuda_, device_view(together, DType::kF32, Dims({c.tokens, ref.rows})),
                              weight_view, ref.type, in)
                      .is_ok());
      std::vector<float> alone(c.out.values.size());
      for (std::int64_t t = 0; t < c.tokens; ++t) {
        void* out = arena_.allocate(static_cast<std::size_t>(ref.rows) * sizeof(float)).value();
        ASSERT_TRUE(ggml_matvec(cuda_, device_view(out, DType::kF32, Dims({1, ref.rows})),
                                weight_view, ref.type, in.narrow(0, t, 1).value())
                        .is_ok());
        ASSERT_TRUE(cuda_
                        .copy_to_host(alone.data() + t * ref.rows, out,
                                      static_cast<std::size_t>(ref.rows) * sizeof(float))
                        .is_ok());
      }
      ASSERT_TRUE(cuda_.synchronize().is_ok());
      EXPECT_EQ(count_differences(together, alone), 0u) << "of " << alone.size();
    }
    arena_.reset();
  }
}

// Each token of an expert product of several tokens equals that token taken alone, bit for bit,
// plain and SwiGLU.
TEST_F(GgmlMatvecGpuTest, EachExpertTokenMatchesItsOneTokenProduct) {
  for (const testing::MmvqRef& ref : refs_) {
    if (ref.expert_cases.empty()) {
      continue;
    }
    const Dims weight_shape({ref.experts, ref.expert_rows, ref.expert_row_bytes});
    const TensorView gate = device_view(
        upload(ref.expert_weights.data(), ref.expert_weights.size()), DType::kU8, weight_shape);
    const TensorView up =
        ref.expert_up_weights.empty()
            ? TensorView()
            : device_view(upload(ref.expert_up_weights.data(), ref.expert_up_weights.size()),
                          DType::kU8, weight_shape);
    for (const bool glu : {false, true}) {
      if (glu && up.rank() == 0) {
        continue;
      }
      for (const testing::ProductCase& c : ref.expert_cases) {
        if (c.tokens < 2 || c.tokens > ggml_matvec_experts_max_tokens(ref.type)) {
          continue;
        }
        SCOPED_TRACE(std::string(ggml_type_name(ref.type)) + " " + ref.expert_tensor + ", " +
                     std::to_string(c.tokens) + " tokens, " + std::to_string(c.n_in) +
                     " activation rows each" + (glu ? ", SwiGLU" : ""));
        const TensorView q = quantized(c, c.tokens * c.n_in, ref.expert_cols);
        const TensorView in =
            device_view(q.data(), DType::kU8, Dims({c.tokens, c.n_in, q.shape()[1]}));
        const TensorView ids =
            device_view(upload(c.ids.data(), c.ids.size() * sizeof(std::int32_t)), DType::kI32,
                        Dims({c.tokens, ref.slots}));
        const auto product = [&](const TensorView& out, const TensorView& x,
                                 const TensorView& chosen) {
          return glu ? ggml_matvec_experts_glu(cuda_, out, gate, up, ref.type, x, chosen)
                     : ggml_matvec_experts(cuda_, out, gate, ref.type, x, chosen);
        };
        void* together = arena_.allocate(c.out.values.size() * sizeof(float)).value();
        ASSERT_TRUE(product(device_view(together, DType::kF32,
                                        Dims({c.tokens, ref.slots, ref.expert_rows})),
                            in, ids)
                        .is_ok());
        const std::size_t per_token = static_cast<std::size_t>(ref.slots * ref.expert_rows);
        std::vector<float> alone(c.out.values.size());
        for (std::int64_t t = 0; t < c.tokens; ++t) {
          void* out = arena_.allocate(per_token * sizeof(float)).value();
          ASSERT_TRUE(product(device_view(out, DType::kF32, Dims({1, ref.slots, ref.expert_rows})),
                              in.narrow(0, t, 1).value(), ids.narrow(0, t, 1).value())
                          .is_ok());
          ASSERT_TRUE(
              cuda_.copy_to_host(alone.data() + t * per_token, out, per_token * sizeof(float))
                  .is_ok());
        }
        ASSERT_TRUE(cuda_.synchronize().is_ok());
        EXPECT_EQ(count_differences(together, alone), 0u) << "of " << alone.size();
      }
    }
    arena_.reset();
  }
}

// One token against llama.cpp's kernel. Several tokens run as several one-token products (see
// EachExpertTokenMatchesItsOneTokenProduct), not as llama.cpp's several-token kernel, whose
// references these cases also hold.
TEST_F(GgmlMatvecGpuTest, ExpertsMatchLlamaCppBitForBit) {
  for (const testing::MmvqRef& ref : refs_) {
    if (ref.expert_cases.empty()) {
      continue;
    }
    void* weights = upload(ref.expert_weights.data(), ref.expert_weights.size());
    const TensorView weight_view = device_view(
        weights, DType::kU8, Dims({ref.experts, ref.expert_rows, ref.expert_row_bytes}));
    for (const testing::ProductCase& c : ref.expert_cases) {
      if (c.tokens != 1) {
        continue;
      }
      SCOPED_TRACE(std::string(ggml_type_name(ref.type)) + " " + ref.expert_tensor + ", " +
                   std::to_string(c.tokens) + " tokens, " + std::to_string(c.n_in) +
                   " activation rows each");
      const TensorView q = quantized(c, c.tokens * c.n_in, ref.expert_cols);
      const TensorView in =
          device_view(q.data(), DType::kU8, Dims({c.tokens, c.n_in, q.shape()[1]}));
      void* ids = upload(c.ids.data(), c.ids.size() * sizeof(std::int32_t));
      void* out = arena_.allocate(c.out.values.size() * sizeof(float)).value();
      const Status status = ggml_matvec_experts(
          cuda_, device_view(out, DType::kF32, Dims({c.tokens, ref.slots, ref.expert_rows})),
          weight_view, ref.type, in, device_view(ids, DType::kI32, Dims({c.tokens, ref.slots})));
      ASSERT_TRUE(status.is_ok()) << status.to_string();
      EXPECT_EQ(count_differences(out, c.out.values), 0u) << "of " << c.out.values.size();
    }
    arena_.reset();
  }
}

TEST_F(GgmlMatvecGpuTest, GluMatchesLlamaCppBitForBit) {
  for (const testing::MmvqRef& ref : refs_) {
    void* gate = upload(ref.weights.data(), ref.weights.size());
    void* up = upload(ref.up_weights.data(), ref.up_weights.size());
    const Dims weight_shape({ref.rows, ref.row_bytes});
    for (const testing::ProductCase& c : ref.glu) {
      SCOPED_TRACE(std::string(ggml_type_name(ref.type)) + " " + ref.tensor + ", " +
                   std::to_string(c.tokens) + " columns");
      const TensorView in = quantized(c, c.tokens, ref.cols);
      void* out = arena_.allocate(c.out.values.size() * sizeof(float)).value();
      const Status status =
          ggml_matvec_glu(cuda_, device_view(out, DType::kF32, Dims({c.tokens, ref.rows})),
                          device_view(gate, DType::kU8, weight_shape),
                          device_view(up, DType::kU8, weight_shape), ref.type, in);
      ASSERT_TRUE(status.is_ok()) << status.to_string();
      EXPECT_EQ(count_differences(out, c.out.values), 0u) << "of " << c.out.values.size();
    }
    arena_.reset();
  }
}

// One token, as ExpertsMatchLlamaCppBitForBit.
TEST_F(GgmlMatvecGpuTest, ExpertsGluMatchLlamaCppBitForBit) {
  for (const testing::MmvqRef& ref : refs_) {
    if (ref.expert_glu_cases.empty()) {
      continue;
    }
    const Dims weight_shape({ref.experts, ref.expert_rows, ref.expert_row_bytes});
    const TensorView gate = device_view(
        upload(ref.expert_weights.data(), ref.expert_weights.size()), DType::kU8, weight_shape);
    const TensorView up =
        device_view(upload(ref.expert_up_weights.data(), ref.expert_up_weights.size()), DType::kU8,
                    weight_shape);
    for (const testing::ProductCase& c : ref.expert_glu_cases) {
      if (c.tokens != 1) {
        continue;
      }
      SCOPED_TRACE(std::string(ggml_type_name(ref.type)) + " " + ref.expert_tensor + ", " +
                   std::to_string(c.tokens) + " tokens, " + std::to_string(c.n_in) +
                   " activation rows each");
      const TensorView q = quantized(c, c.tokens * c.n_in, ref.expert_cols);
      const TensorView in =
          device_view(q.data(), DType::kU8, Dims({c.tokens, c.n_in, q.shape()[1]}));
      void* ids = upload(c.ids.data(), c.ids.size() * sizeof(std::int32_t));
      void* out = arena_.allocate(c.out.values.size() * sizeof(float)).value();
      const Status status = ggml_matvec_experts_glu(
          cuda_, device_view(out, DType::kF32, Dims({c.tokens, ref.slots, ref.expert_rows})), gate,
          up, ref.type, in, device_view(ids, DType::kI32, Dims({c.tokens, ref.slots})));
      ASSERT_TRUE(status.is_ok()) << status.to_string();
      EXPECT_EQ(count_differences(out, c.out.values), 0u) << "of " << c.out.values.size();
    }
    arena_.reset();
  }
}

// llama.cpp's references use whole blocks of expert rows. With a partial last block (33 rows, taken
// in twos or fours) each row must come out as it does inside a longer matrix, and
// nothing past the last row may be read or written (compute-sanitizer checks the second part).
TEST_F(GgmlMatvecGpuTest, ExpertsWithAPartialRowBlockMatchWholeBlocks) {
  for (const testing::MmvqRef& ref : refs_) {
    if (ref.expert_cases.empty()) {
      continue;
    }
    constexpr std::int64_t kShort = 33;
    ASSERT_GT(ref.expert_rows, kShort);
    for (const testing::ProductCase& c : ref.expert_cases) {
      if (c.n_in != 1 || c.tokens != 1) {
        continue;
      }
      SCOPED_TRACE(std::string(ggml_type_name(ref.type)) + ", " + std::to_string(c.tokens) +
                   " tokens");
      // The first kShort rows of every expert, packed into their own matrices.
      std::vector<std::uint8_t> short_weights;
      for (std::int64_t e = 0; e < ref.experts; ++e) {
        const auto* first = ref.expert_weights.data() + e * ref.expert_rows * ref.expert_row_bytes;
        short_weights.insert(short_weights.end(), first, first + kShort * ref.expert_row_bytes);
      }
      void* weights = upload(short_weights.data(), short_weights.size());
      const TensorView q = quantized(c, c.tokens, ref.expert_cols);
      const TensorView in = device_view(q.data(), DType::kU8, Dims({c.tokens, 1, q.shape()[1]}));
      void* ids = upload(c.ids.data(), c.ids.size() * sizeof(std::int32_t));
      void* out =
          arena_.allocate(static_cast<std::size_t>(c.tokens * ref.slots * kShort) * sizeof(float))
              .value();
      const Status status = ggml_matvec_experts(
          cuda_, device_view(out, DType::kF32, Dims({c.tokens, ref.slots, kShort})),
          device_view(weights, DType::kU8, Dims({ref.experts, kShort, ref.expert_row_bytes})),
          ref.type, in, device_view(ids, DType::kI32, Dims({c.tokens, ref.slots})));
      ASSERT_TRUE(status.is_ok()) << status.to_string();

      std::vector<float> expected;
      for (std::int64_t ts = 0; ts < c.tokens * ref.slots; ++ts) {
        const float* first = c.out.values.data() + ts * ref.expert_rows;
        expected.insert(expected.end(), first, first + kShort);
      }
      EXPECT_EQ(count_differences(out, expected), 0u) << "of " << expected.size();
      arena_.reset();
    }
  }
}

TEST_F(GgmlMatvecGpuTest, NegativeExpertIdsGiveZeroRows) {
  for (const testing::MmvqRef& ref : refs_) {
    if (ref.expert_cases.empty()) {
      continue;
    }
    for (const testing::ProductCase& c : ref.expert_cases) {
      if (c.n_in != 1 || c.tokens != 1) {
        continue;
      }
      SCOPED_TRACE(std::string(ggml_type_name(ref.type)) + ", " + std::to_string(c.tokens) +
                   " tokens");
      std::vector<std::int32_t> ids = c.ids;
      ids[1] = -1; // second slot of the first token
      void* weights = upload(ref.expert_weights.data(), ref.expert_weights.size());
      const TensorView q = quantized(c, c.tokens, ref.expert_cols);
      const TensorView in = device_view(q.data(), DType::kU8, Dims({c.tokens, 1, q.shape()[1]}));
      void* id_data = upload(ids.data(), ids.size() * sizeof(std::int32_t));
      void* out = arena_.allocate(c.out.values.size() * sizeof(float)).value();
      const Status status = ggml_matvec_experts(
          cuda_, device_view(out, DType::kF32, Dims({c.tokens, ref.slots, ref.expert_rows})),
          device_view(weights, DType::kU8,
                      Dims({ref.experts, ref.expert_rows, ref.expert_row_bytes})),
          ref.type, in, device_view(id_data, DType::kI32, Dims({c.tokens, ref.slots})));
      ASSERT_TRUE(status.is_ok()) << status.to_string();

      std::vector<float> expected = c.out.values;
      std::fill(expected.begin() + ref.expert_rows, expected.begin() + 2 * ref.expert_rows, 0.0f);
      EXPECT_EQ(count_differences(out, expected), 0u) << "of " << expected.size();
      arena_.reset();
    }
  }
}

} // namespace
} // namespace cookillm
