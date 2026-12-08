#include "core/ggml_type.hpp"

#include <gtest/gtest.h>

namespace cookillm {
namespace {

TEST(GgmlType, BlockAndTypeSizesMatchGgml) {
  struct Expected {
    GgmlType type;
    std::uint32_t block;
    std::uint32_t bytes;
  };
  // The 13 types in the Qwen4 IQ3_XXS file, from gguf-py's GGML_QUANT_SIZES.
  for (const Expected& e :
       {Expected{GgmlType::kF32, 1, 4}, Expected{GgmlType::kBF16, 1, 2},
        Expected{GgmlType::kQ8_0, 32, 34}, Expected{GgmlType::kQ4_K, 256, 144},
        Expected{GgmlType::kQ5_K, 256, 176}, Expected{GgmlType::kQ6_K, 256, 210},
        Expected{GgmlType::kIQ1_M, 256, 56}, Expected{GgmlType::kIQ2_XXS, 256, 66},
        Expected{GgmlType::kIQ2_XS, 256, 74}, Expected{GgmlType::kIQ2_S, 256, 82},
        Expected{GgmlType::kIQ3_XXS, 256, 98}, Expected{GgmlType::kIQ3_S, 256, 110},
        Expected{GgmlType::kIQ4_XS, 256, 136}}) {
    EXPECT_EQ(ggml_block_size(e.type), e.block) << ggml_type_name(e.type);
    EXPECT_EQ(ggml_type_size(e.type), e.bytes) << ggml_type_name(e.type);
  }
}

TEST(GgmlType, IdsRoundTripAndRetiredIdsAreAbsent) {
  for (std::uint32_t id = 0; id < 64; ++id) {
    const auto type = ggml_type_from_id(id);
    const bool retired = id == 4 || id == 5 || (id >= 31 && id <= 33) || (id >= 36 && id <= 38);
    if (retired || id > 43) {
      EXPECT_FALSE(type.has_value()) << id;
      continue;
    }
    ASSERT_TRUE(type.has_value()) << id;
    EXPECT_EQ(static_cast<std::uint32_t>(*type), id);
    EXPECT_FALSE(ggml_type_name(*type).empty());
  }
}

TEST(GgmlType, RowBytesNeedWholeBlocks) {
  EXPECT_EQ(ggml_row_bytes(GgmlType::kIQ3_XXS, 2048), 8u * 98u);
  EXPECT_EQ(ggml_row_bytes(GgmlType::kQ8_0, 64), 2u * 34u);
  EXPECT_EQ(ggml_row_bytes(GgmlType::kF32, 3), 12u);
  EXPECT_EQ(ggml_row_bytes(GgmlType::kQ8_0, 0), 0u);
  EXPECT_FALSE(ggml_row_bytes(GgmlType::kIQ3_XXS, 100).has_value());
  EXPECT_FALSE(ggml_row_bytes(GgmlType::kF64, 1ull << 62).has_value());
}

} // namespace
} // namespace cookillm
