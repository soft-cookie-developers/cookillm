#include "runtime/batch_scheduler.hpp"

#include <algorithm>
#include <chrono>
#include <string>
#include <utility>

namespace cookillm {
namespace {

double now_seconds() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool cancelled(const BatchJob& job) {
  return job.cancel != nullptr && job.cancel->load();
}

void end(BatchJob& job, BatchOutcome outcome) {
  if (job.on_done) {
    job.on_done(outcome);
  }
}

} // namespace

struct BatchScheduler::Active {
  BatchJob job;
  Sampler sampler;
  int seq = 0;
  std::size_t fed = 0;    // prompt tokens fed so far
  std::int32_t next = -1; // the sampled token to feed, once the prompt is in
  BatchOutcome outcome;
  double started = 0.0;     // when its sequence started
  double first_token = 0.0; // when its first token was sampled

  bool reading() const { return fed < job.prompt.size(); }
};

BatchScheduler::BatchScheduler(StepSession& session) : session_(&session) {}

BatchScheduler::~BatchScheduler() = default;

void BatchScheduler::submit(BatchJob job) {
  BatchOutcome refused;
  refused.prompt_tokens = static_cast<int>(job.prompt.size());
  const auto window = static_cast<std::size_t>(session_->max_tokens());
  if (job.prompt.empty() || job.max_new_tokens < 1 ||
      job.prompt.size() + static_cast<std::size_t>(job.max_new_tokens) > window) {
    refused.status = Status(StatusCode::kInvalidArgument,
                            "the prompt (" + std::to_string(job.prompt.size()) +
                                " tokens) and at least one new token must fit in the window (" +
                                std::to_string(window) + " tokens)");
    end(job, refused);
    return;
  }
  if (Result<Sampler> sampler = Sampler::create(job.sampling); !sampler.is_ok()) {
    refused.status = sampler.status();
    end(job, refused);
    return;
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!stopping_) {
      queue_.emplace_back(std::move(job), now_seconds());
      wake_.notify_one();
      return;
    }
  }
  refused.finish = FinishReason::kCancelled;
  end(job, refused);
}

void BatchScheduler::shutdown() {
  std::lock_guard<std::mutex> lock(mutex_);
  stopping_ = true;
  wake_.notify_one();
}

int BatchScheduler::pending() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return static_cast<int>(queue_.size()) + running_.load();
}

void BatchScheduler::run() {
  for (;;) {
    {
      std::unique_lock<std::mutex> lock(mutex_);
      wake_.wait(lock, [&] { return stopping_ || !queue_.empty() || !active_.empty(); });
      if (stopping_) {
        break;
      }
    }
    admit();
    if (active_.empty()) {
      continue;
    }
    if (const Status status = step(); !status.is_ok()) {
      fail_all(status);
    }
  }
  while (!active_.empty()) {
    finish(active_.size() - 1, FinishReason::kCancelled, Status::ok());
  }
  std::deque<std::pair<BatchJob, double>> left;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    left.swap(queue_);
  }
  for (auto& [job, submitted] : left) {
    BatchOutcome outcome;
    outcome.finish = FinishReason::kCancelled;
    outcome.prompt_tokens = static_cast<int>(job.prompt.size());
    end(job, outcome);
  }
}

void BatchScheduler::admit() {
  while (static_cast<int>(active_.size()) < session_->max_sequences()) {
    std::pair<BatchJob, double> queued;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (queue_.empty()) {
        return;
      }
      queued = std::move(queue_.front());
      queue_.pop_front();
    }
    BatchJob& job = queued.first;
    BatchOutcome outcome;
    outcome.prompt_tokens = static_cast<int>(job.prompt.size());
    outcome.queued_seconds = now_seconds() - queued.second;
    if (cancelled(job)) {
      outcome.finish = FinishReason::kCancelled;
      end(job, outcome);
      continue;
    }
    Result<int> seq = session_->add_sequence();
    if (!seq.is_ok()) {
      outcome.status = seq.status();
      end(job, outcome);
      continue;
    }
    // submit() checked the parameters.
    Sampler sampler = Sampler::create(job.sampling).value();
    active_.push_back(std::make_unique<Active>(Active{
        std::move(job), std::move(sampler), seq.value(), 0, -1, outcome, now_seconds(), 0.0}));
    ++running_;
  }
}

std::optional<FinishReason> BatchScheduler::take(Active& job, std::int32_t token) {
  if (job.outcome.new_tokens == 0) {
    job.first_token = now_seconds();
  }
  ++job.outcome.new_tokens;
  job.next = token;
  const bool go_on = job.job.on_token ? job.job.on_token(token) : true;
  const bool stop =
      std::find(job.job.stop_ids.begin(), job.job.stop_ids.end(), token) != job.job.stop_ids.end();
  if (!go_on || stop) {
    return FinishReason::kStop;
  }
  if (job.outcome.new_tokens >= job.job.max_new_tokens) {
    return FinishReason::kLength;
  }
  return std::nullopt;
}

Status BatchScheduler::verify(const std::vector<std::size_t>& jobs,
                              std::vector<std::pair<std::size_t, FinishReason>>& done) {
  std::vector<int> seqs;
  std::vector<std::int32_t> next;
  for (const std::size_t i : jobs) {
    seqs.push_back(active_[i]->seq);
    next.push_back(active_[i]->next);
  }
  std::vector<std::int32_t> guesses;
  COOKILLM_ASSIGN_OR_RETURN(guesses, session_->draft(seqs, next));
  std::vector<float> logits;
  COOKILLM_ASSIGN_OR_RETURN(logits, session_->verify(seqs, next, guesses));
  const std::size_t vocab = logits.size() / (2 * jobs.size());
  const std::span<const float> rows(logits);
  for (std::size_t j = 0; j < jobs.size(); ++j) {
    Active& job = *active_[jobs[j]];
    std::int32_t after = 0;
    COOKILLM_ASSIGN_OR_RETURN(
        after, job.sampler.sample_with_draft(rows.subspan(2 * j * vocab, vocab), guesses[j]));
    const bool kept = after == guesses[j];
    COOKILLM_RETURN_IF_ERROR(session_->settle(job.seq, kept));
    ++job.outcome.drafts;
    std::optional<FinishReason> ended = take(job, after);
    if (kept) {
      ++job.outcome.accepted;
      if (!ended.has_value()) {
        std::int32_t then = 0;
        COOKILLM_ASSIGN_OR_RETURN(then,
                                  job.sampler.sample(rows.subspan((2 * j + 1) * vocab, vocab)));
        ended = take(job, then);
      }
    }
    if (ended.has_value()) {
      done.emplace_back(jobs[j], *ended);
    }
  }
  return Status::ok();
}

Status BatchScheduler::step() {
  // Jobs cancelled since the last step end before it.
  for (std::size_t i = active_.size(); i-- > 0;) {
    if (cancelled(active_[i]->job)) {
      finish(i, FinishReason::kCancelled, Status::ok());
    }
  }
  if (active_.empty()) {
    return Status::ok();
  }
  std::vector<std::pair<std::size_t, FinishReason>> done;
  // Sampling jobs with room take a speculative step of their own.
  std::vector<std::size_t> speculating;
  std::vector<bool> handled(active_.size(), false);
  if (session_->drafts()) {
    for (std::size_t i = 0; i < active_.size(); ++i) {
      if (!active_[i]->reading() && session_->can_verify(active_[i]->seq)) {
        speculating.push_back(i);
        handled[i] = true;
      }
    }
    if (!speculating.empty()) {
      COOKILLM_RETURN_IF_ERROR(verify(speculating, done));
    }
  }
  const auto budget = static_cast<std::size_t>(session_->max_step_tokens());
  std::vector<int> seqs;
  std::vector<std::int32_t> ids;
  std::vector<int> outputs;
  std::vector<std::size_t> output_jobs; // the active job of each output row
  // Sampling jobs first, one token each, so that a long prompt never holds them back.
  for (std::size_t i = 0; i < active_.size(); ++i) {
    const Active& job = *active_[i];
    if (!job.reading() && !handled[i]) {
      outputs.push_back(static_cast<int>(seqs.size()));
      output_jobs.push_back(i);
      seqs.push_back(job.seq);
      ids.push_back(job.next);
    }
  }
  // Then the prompts, oldest first, in as long runs as the step has room for.
  for (std::size_t i = 0; i < active_.size() && seqs.size() < budget; ++i) {
    Active& job = *active_[i];
    if (!job.reading()) {
      continue;
    }
    const std::size_t take_count = std::min(budget - seqs.size(), job.job.prompt.size() - job.fed);
    seqs.insert(seqs.end(), take_count, job.seq);
    ids.insert(ids.end(), job.job.prompt.begin() + static_cast<std::ptrdiff_t>(job.fed),
               job.job.prompt.begin() + static_cast<std::ptrdiff_t>(job.fed + take_count));
    job.fed += take_count;
    if (!job.reading()) {
      outputs.push_back(static_cast<int>(seqs.size()) - 1);
      output_jobs.push_back(i);
    }
  }
  if (!seqs.empty()) {
    std::vector<float> logits;
    COOKILLM_ASSIGN_OR_RETURN(logits, session_->step(seqs, ids, outputs));
    const std::size_t vocab = outputs.empty() ? 0 : logits.size() / outputs.size();
    for (std::size_t row = 0; row < outputs.size(); ++row) {
      Active& job = *active_[output_jobs[row]];
      std::int32_t next = 0;
      COOKILLM_ASSIGN_OR_RETURN(
          next, job.sampler.sample(std::span<const float>(logits).subspan(row * vocab, vocab)));
      if (const std::optional<FinishReason> ended = take(job, next); ended.has_value()) {
        done.emplace_back(output_jobs[row], *ended);
      }
    }
  }
  // From the back, so the indices of the others hold.
  std::sort(done.begin(), done.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });
  for (const auto& [index, reason] : done) {
    finish(index, reason, Status::ok());
  }
  return Status::ok();
}

void BatchScheduler::finish(std::size_t index, FinishReason reason, Status status) {
  std::unique_ptr<Active> job = std::move(active_[index]);
  active_.erase(active_.begin() + static_cast<std::ptrdiff_t>(index));
  --running_;
  const double now = now_seconds();
  BatchOutcome& outcome = job->outcome;
  if (outcome.new_tokens > 0) {
    outcome.prompt_seconds = job->first_token - job->started;
    outcome.decode_seconds = now - job->first_token;
  } else {
    outcome.prompt_seconds = now - job->started;
  }
  const Status removed = session_->remove_sequence(job->seq);
  if (status.is_ok() && !removed.is_ok()) {
    status = removed;
  }
  outcome.status = status;
  outcome.finish = status.is_ok() ? reason : FinishReason::kError;
  end(job->job, outcome);
}

void BatchScheduler::fail_all(const Status& status) {
  while (!active_.empty()) {
    finish(active_.size() - 1, FinishReason::kError, status);
  }
}

} // namespace cookillm
