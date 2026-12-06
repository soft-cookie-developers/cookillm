#include "io/generation_config.hpp"

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

using Ids = std::vector<std::int32_t>;

TEST(GenerationConfig, ReadsOneEosIdOrAList) {
  EXPECT_EQ(parse_generation_config(nlohmann::json::parse(R"({"eos_token_id": [248046, 248044]})"))
                .value()
                .eos_token_ids,
            (Ids{248046, 248044}));
  EXPECT_EQ(parse_generation_config(nlohmann::json::parse(R"({"eos_token_id": 7})"))
                .value()
                .eos_token_ids,
            (Ids{7}));
  EXPECT_TRUE(parse_generation_config(nlohmann::json::parse(R"({"top_p": 0.9})"))
                  .value()
                  .eos_token_ids.empty());
}

TEST(GenerationConfig, RejectsIdsThatAreNotTokenIds) {
  EXPECT_EQ(parse_generation_config(nlohmann::json::parse(R"({"eos_token_id": [1, -2]})"))
                .status()
                .message(),
            "generation_config: eos_token_id holds -2, not a token id");
  EXPECT_EQ(
      parse_generation_config(nlohmann::json::parse(R"({"eos_token_id": "2"})")).status().code(),
      StatusCode::kParseError);
}

} // namespace
} // namespace cookillm
