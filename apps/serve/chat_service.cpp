#include "chat_service.hpp"

#include <string>
#include <utility>

namespace cookillm::serve {

std::optional<CompletionEvent> Completion::next(std::chrono::milliseconds wait) {
  std::unique_lock<std::mutex> lock(mutex_);
  if (!ready_.wait_for(lock, wait, [&] { return !events_.empty(); })) {
    return std::nullopt;
  }
  CompletionEvent event = std::move(events_.front());
  events_.pop_front();
  return event;
}

void Completion::post(CompletionEvent event) {
  std::lock_guard<std::mutex> lock(mutex_);
  events_.push_back(std::move(event));
  ready_.notify_one();
}

Result<std::shared_ptr<Completion>> ChatService::start(const ChatRequest& request) {
  std::string prompt;
  COOKILLM_ASSIGN_OR_RETURN(prompt, chat_->render(request.messages.dump(), request.render));
  std::vector<std::int32_t> ids;
  // As llama-server tokenizes a rendered prompt: special-token text parsed.
  COOKILLM_ASSIGN_OR_RETURN(ids, tokenizer_->encode(prompt, /*add_special=*/true,
                                                    /*parse_special=*/true));
  const int prompt_tokens = static_cast<int>(ids.size());
  const int room = window_ - prompt_tokens;
  const int max_new = request.max_tokens.value_or(room);
  if (room < 1 || max_new > room) {
    return Status(StatusCode::kInvalidArgument,
                  "the prompt is " + std::to_string(prompt_tokens) + " tokens and asks for " +
                      std::to_string(max_new) + " more, past the window of " +
                      std::to_string(window_));
  }

  auto completion = std::make_shared<Completion>();
  completion->prompt_tokens_ = prompt_tokens;
  TextStreamOptions text;
  text.stop = request.stop;
  text.starts_in_reasoning = TextStream::opens_reasoning(prompt, text);
  const Tokenizer* tokenizer = tokenizer_;
  // Owned by the job's callbacks, which run on the scheduler's thread one after another.
  auto stream = std::make_shared<TextStream>(
      [tokenizer](std::int32_t id) { return tokenizer->piece(id, /*render_special=*/true); },
      std::move(text));
  auto failure = std::make_shared<Status>();

  BatchJob job;
  job.prompt = std::move(ids);
  job.sampling = request.sampling;
  job.max_new_tokens = max_new;
  job.cancel = completion->cancel_;
  job.on_token = [completion, stream, failure, tokenizer](std::int32_t id) {
    if (tokenizer->ends_generation(id)) {
      return false;
    }
    Result<TextDelta> delta = stream->push(id);
    if (!delta.is_ok()) {
      *failure = delta.status();
      return false;
    }
    if (!delta.value().empty()) {
      CompletionEvent event;
      event.delta = std::move(delta).value();
      completion->post(std::move(event));
    }
    return !stream->stopped();
  };
  job.on_done = [completion, stream, failure](const BatchOutcome& outcome) {
    CompletionEvent event;
    event.done = true;
    event.outcome = outcome;
    if (!failure->is_ok() && outcome.status.is_ok()) {
      event.outcome.status = *failure;
      event.outcome.finish = FinishReason::kError;
    }
    event.stopped_by_text = stream->stopped();
    event.delta = stream->finish();
    completion->post(std::move(event));
  };
  scheduler_->submit(std::move(job));
  return completion;
}

} // namespace cookillm::serve
