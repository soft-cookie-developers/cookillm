#include "runtime/batch_scheduler.hpp"

#include <condition_variable>
#include <cstdint>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

constexpr int kVocab = 8;

// A session that records each step and answers with logits whose largest entry is the number of
// tokens the row's sequence holds, modulo the vocabulary.
class FakeSession final : public StepSession {
public:
  FakeSession(int max_sequences, int max_step_tokens, int max_tokens)
      : max_sequences_(max_sequences), max_step_tokens_(max_step_tokens), max_tokens_(max_tokens) {}

  Result<int> add_sequence() override {
    for (int seq = 0; seq < max_sequences_; ++seq) {
      if (!lengths_.contains(seq)) {
        lengths_[seq] = 0;
        return seq;
      }
    }
    return Status(StatusCode::kOutOfMemory, "no free sequence");
  }
  Status remove_sequence(int seq) override {
    lengths_.erase(seq);
    ++removed;
    return Status::ok();
  }
  Result<std::vector<float>> step(std::span<const int> seqs, std::span<const std::int32_t> ids,
                                  std::span<const int> outputs) override {
    steps.push_back({std::vector<int>(seqs.begin(), seqs.end()),
                     std::vector<std::int32_t>(ids.begin(), ids.end()),
                     std::vector<int>(outputs.begin(), outputs.end())});
    std::vector<int> after(seqs.size());
    for (std::size_t i = 0; i < seqs.size(); ++i) {
      after[i] = ++lengths_.at(seqs[i]);
    }
    std::vector<float> logits(outputs.size() * kVocab, 0.0f);
    for (std::size_t row = 0; row < outputs.size(); ++row) {
      logits[row * kVocab + static_cast<std::size_t>(after[static_cast<std::size_t>(outputs[row])] %
                                                     kVocab)] = 1.0f;
    }
    return logits;
  }
  int max_step_tokens() const override { return max_step_tokens_; }
  int max_sequences() const override { return max_sequences_; }
  int max_tokens() const override { return max_tokens_; }

  struct Step {
    std::vector<int> seqs;
    std::vector<std::int32_t> ids;
    std::vector<int> outputs;
  };
  std::vector<Step> steps;
  int removed = 0;

private:
  int max_sequences_;
  int max_step_tokens_;
  int max_tokens_;
  std::map<int, int> lengths_;
};

struct Result_ {
  std::vector<std::int32_t> tokens;
  BatchOutcome outcome;
  bool done = false;
};

// Runs `jobs` to the end on a scheduler thread; job i reports into results[i].
std::vector<Result_> run_all(FakeSession& session, std::vector<BatchJob> jobs) {
  BatchScheduler scheduler(session);
  std::vector<Result_> results(jobs.size());
  std::mutex mutex;
  std::condition_variable all_done;
  std::size_t finished = 0;
  for (std::size_t i = 0; i < jobs.size(); ++i) {
    auto inner = jobs[i].on_token;
    jobs[i].on_token = [&results, i, inner](std::int32_t id) {
      results[i].tokens.push_back(id);
      return inner ? inner(id) : true;
    };
    jobs[i].on_done = [&, i](const BatchOutcome& outcome) {
      std::lock_guard<std::mutex> lock(mutex);
      results[i].outcome = outcome;
      results[i].done = true;
      ++finished;
      all_done.notify_one();
    };
    scheduler.submit(std::move(jobs[i]));
  }
  std::thread runner([&] { scheduler.run(); });
  {
    std::unique_lock<std::mutex> lock(mutex);
    all_done.wait(lock, [&] { return finished == results.size(); });
  }
  scheduler.shutdown();
  runner.join();
  return results;
}

BatchJob job(std::vector<std::int32_t> prompt, int max_new) {
  BatchJob made;
  made.prompt = std::move(prompt);
  made.max_new_tokens = max_new;
  return made;
}

TEST(BatchScheduler, SamplesFirstThenFillsTheStepWithPrompts) {
  FakeSession session(2, 4, 64);
  const auto results = run_all(session, {job({1, 2, 3, 4, 5}, 2), job({6, 7, 8}, 2)});
  ASSERT_GE(session.steps.size(), 3u);
  // Both jobs start together: the first prompt takes the whole first step.
  EXPECT_EQ(session.steps[0].seqs, (std::vector<int>{0, 0, 0, 0}));
  EXPECT_TRUE(session.steps[0].outputs.empty());
  // Its last token, then three of the second prompt, which ends there too.
  EXPECT_EQ(session.steps[1].seqs, (std::vector<int>{0, 1, 1, 1}));
  EXPECT_EQ(session.steps[1].ids, (std::vector<std::int32_t>{5, 6, 7, 8}));
  EXPECT_EQ(session.steps[1].outputs, (std::vector<int>{0, 3}));
  // Then both sample, one token each, fed back.
  EXPECT_EQ(session.steps[2].seqs, (std::vector<int>{0, 1}));
  EXPECT_EQ(session.steps[2].ids, (std::vector<std::int32_t>{5 % kVocab, 3}));
  for (const Result_& r : results) {
    EXPECT_TRUE(r.outcome.status.is_ok()) << r.outcome.status.to_string();
    EXPECT_EQ(r.outcome.finish, FinishReason::kLength);
    EXPECT_EQ(r.outcome.new_tokens, 2);
  }
  EXPECT_EQ(results[0].tokens, (std::vector<std::int32_t>{5, 6}));
  EXPECT_EQ(results[1].tokens, (std::vector<std::int32_t>{3, 4}));
  EXPECT_EQ(session.removed, 2);
}

TEST(BatchScheduler, AJobWaitsForAFreeSequence) {
  FakeSession session(1, 8, 64);
  const auto results = run_all(session, {job({1, 2}, 1), job({3, 4, 5}, 1)});
  ASSERT_EQ(session.steps.size(), 2u);
  EXPECT_EQ(session.steps[0].ids, (std::vector<std::int32_t>{1, 2}));
  EXPECT_EQ(session.steps[1].ids, (std::vector<std::int32_t>{3, 4, 5}));
  EXPECT_EQ(results[1].tokens, (std::vector<std::int32_t>{3}));
}

TEST(BatchScheduler, EndsOnAStopIdOrWhenOnTokenSaysSo) {
  FakeSession session(2, 8, 64);
  BatchJob stops = job({1, 2}, 10);
  stops.stop_ids = {4};
  BatchJob refuses = job({1, 2, 3}, 10);
  refuses.on_token = [](std::int32_t id) { return id != 5; };
  const auto results = run_all(session, {std::move(stops), std::move(refuses)});
  EXPECT_EQ(results[0].tokens, (std::vector<std::int32_t>{2, 3, 4}));
  EXPECT_EQ(results[0].outcome.finish, FinishReason::kStop);
  EXPECT_EQ(results[1].tokens, (std::vector<std::int32_t>{3, 4, 5}));
  EXPECT_EQ(results[1].outcome.finish, FinishReason::kStop);
}

TEST(BatchScheduler, RefusesWhatCannotFitAndCancels) {
  FakeSession session(2, 8, 10);
  BatchJob cancelled = job({1}, 3);
  cancelled.cancel = std::make_shared<std::atomic<bool>>(true);
  const auto results = run_all(
      session, {job({}, 1), job({1, 2, 3, 4, 5, 6, 7, 8}, 3), job({1}, 1), std::move(cancelled)});
  EXPECT_EQ(results[0].outcome.status.code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(results[1].outcome.status.code(), StatusCode::kInvalidArgument);
  EXPECT_TRUE(results[2].outcome.status.is_ok());
  EXPECT_EQ(results[3].outcome.finish, FinishReason::kCancelled);
  EXPECT_TRUE(results[3].tokens.empty());
}

} // namespace
} // namespace cookillm
