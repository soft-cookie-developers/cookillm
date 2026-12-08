// dequantize_ggml on the host against gguf-py, on real rows of every block type in the GGUF
// checkpoint. Needs COOKILLM_GGUF_PATH and COOKILLM_REF_DIR in host.env and references from
// tools/ref/make_refs.sh; skipped otherwise.

#include "core/host_backend.hpp"
#include "kernels/dequant.hpp"
#include "support/gguf_refs.hpp"

#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

TEST(GgmlDequantReference, HostMatchesGgufPyExactly) {
  Result<std::vector<testing::GgufDequantRef>> refs = testing::load_gguf_dequant_refs();
  if (!refs.is_ok()) {
    GTEST_SKIP() << refs.status().message();
  }
  ASSERT_EQ(refs.value().size(), 11u) << "one reference per block type in the checkpoint";
  HostBackend backend;
  for (testing::GgufDequantRef& ref : refs.value()) {
    SCOPED_TRACE(std::string(ggml_type_name(ref.type)) + " " + ref.tensor);
    std::vector<float> out(ref.values.values.size(), -1.0f);
    const Status status = dequantize_ggml(
        backend,
        TensorView::contiguous(out.data(), DType::kF32, Dims({ref.rows(), ref.cols}), Device::kHost)
            .value(),
        TensorView::contiguous(ref.blocks.data(), DType::kU8, Dims({ref.rows(), ref.row_bytes}),
                               Device::kHost)
            .value(),
        ref.type);
    ASSERT_TRUE(status.is_ok()) << status.to_string();

    // Bit patterns, so a signed zero or a NaN counts too.
    std::size_t mismatches = 0;
    std::size_t first = out.size();
    for (std::size_t i = 0; i < out.size(); ++i) {
      if (std::memcmp(&out[i], &ref.values.values[i], sizeof(float)) != 0) {
        first = mismatches == 0 ? i : first;
        ++mismatches;
      }
    }
    EXPECT_EQ(mismatches, 0u) << "first at " << first << ": " << out[first] << " vs "
                              << ref.values.values[first];
  }
}

} // namespace
} // namespace cookillm
