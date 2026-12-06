#include "common/token_ids.hpp"

#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm::apps {
namespace {

TEST(ParseTokenIds, TakesCommasAndWhitespace) {
  const Result<std::vector<std::int32_t>> ids = parse_token_ids(" 760,6511\n314\t9338 ,369\n");
  ASSERT_TRUE(ids.is_ok()) << ids.status().to_string();
  EXPECT_EQ(ids.value(), (std::vector<std::int32_t>{760, 6511, 314, 9338, 369}));
}

TEST(ParseTokenIds, NamesTheItemAtFault) {
  EXPECT_EQ(parse_token_ids("1,x2,3").status().message(), "\"x2\" is not a token id");
  EXPECT_EQ(parse_token_ids("1,-2").status().message(), "\"-2\" is not a token id");
  EXPECT_EQ(parse_token_ids("99999999999").status().message(), "\"99999999999\" is not a token id");
  EXPECT_EQ(parse_token_ids(" ,\n").status().message(), "no token ids");
}

TEST(ReadTokenIds, ReadsAFileAndNamesItInErrors) {
  const std::filesystem::path path =
      std::filesystem::temp_directory_path() / ("cookillm_ids_" + std::to_string(::getpid()));
  {
    std::ofstream file(path);
    file << "1 2\n3\n";
  }
  const Result<std::vector<std::int32_t>> ids = read_token_ids(path.string());
  ASSERT_TRUE(ids.is_ok()) << ids.status().to_string();
  EXPECT_EQ(ids.value(), (std::vector<std::int32_t>{1, 2, 3}));
  {
    std::ofstream file(path);
    file << "1 two\n";
  }
  EXPECT_EQ(read_token_ids(path.string()).status().message(),
            path.string() + ": \"two\" is not a token id");
  std::filesystem::remove(path);
  EXPECT_EQ(read_token_ids(path.string()).status().code(), StatusCode::kNotFound);
}

} // namespace
} // namespace cookillm::apps
