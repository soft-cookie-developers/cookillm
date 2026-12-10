#include "support/model_checks.hpp"

#include "runtime/generator.hpp"
#include "support/model_run.hpp"

#include <array>
#include <span>
#include <string>

#include <gtest/gtest.h>

namespace cookillm::testing {

void expect_sequences_kept_apart(Backend& backend, const Model& model,
                                 const std::vector<std::int32_t>& a,
                                 const std::vector<std::int32_t>& b) {
  const auto alone_a = decode_with_generator(backend, model, a);
  const auto alone_b = decode_with_generator(backend, model, b);
  ASSERT_TRUE(alone_a.is_ok()) << alone_a.status().to_string();
  ASSERT_TRUE(alone_b.is_ok()) << alone_b.status().to_string();

  GeneratorLimits limits;
  limits.max_seqs = 2;
  limits.max_tokens = static_cast<int>(std::max(a.size(), b.size()));
  // Small blocks, so the sequences interleave their blocks and the reused sequence gets
  // blocks the removed one wrote.
  limits.block_size = 2;
  Result<Generator> made = Generator::create(backend, model, limits);
  ASSERT_TRUE(made.is_ok()) << made.status().to_string();
  Generator& generator = made.value();
  const int seq_a = generator.add_sequence().value();
  const int seq_b = generator.add_sequence().value();
  const auto vocab = static_cast<std::size_t>(model.vocab());

  std::size_t next_a = 0;
  std::size_t next_b = 0;
  for (int step = 0; next_a < a.size() || next_b < b.size(); ++step) {
    std::vector<int> seqs;
    std::vector<std::int32_t> ids;
    const bool b_first = step % 2 == 1;
    auto push_b = [&]() {
      if (step >= 1 && next_b < b.size()) {
        seqs.push_back(seq_b);
        ids.push_back(b[next_b]);
      }
    };
    if (b_first) {
      push_b();
    }
    if (next_a < a.size()) {
      seqs.push_back(seq_a);
      ids.push_back(a[next_a]);
    }
    if (!b_first) {
      push_b();
    }
    const auto logits = generator.step(seqs, ids);
    ASSERT_TRUE(logits.is_ok()) << logits.status().to_string();
    for (std::size_t r = 0; r < seqs.size(); ++r) {
      const std::vector<float> row(logits.value().begin() + static_cast<std::ptrdiff_t>(r * vocab),
                                   logits.value().begin() +
                                       static_cast<std::ptrdiff_t>((r + 1) * vocab));
      if (seqs[r] == seq_a) {
        EXPECT_EQ(row, alone_a.value()[next_a]) << "sequence a, token " << next_a;
      } else {
        EXPECT_EQ(row, alone_b.value()[next_b]) << "sequence b, token " << next_b;
      }
    }
    next_a += next_a < a.size() ? 1 : 0;
    next_b += step >= 1 && next_b < b.size() ? 1 : 0;
  }

  ASSERT_TRUE(generator.remove_sequence(seq_a).is_ok());
  const int reused = generator.add_sequence().value();
  EXPECT_EQ(reused, seq_a);
  const std::array<int, 1> seqs = {reused};
  for (std::size_t t = 0; t < b.size(); ++t) {
    const auto logits = generator.step(seqs, std::span<const std::int32_t>(&b[t], 1));
    ASSERT_TRUE(logits.is_ok()) << logits.status().to_string();
    EXPECT_EQ(logits.value(), alone_b.value()[t]) << "reused slot, token " << t;
  }
}

} // namespace cookillm::testing
