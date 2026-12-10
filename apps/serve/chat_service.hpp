#pragma once

// A chat request carried through the engine: its messages rendered by the checkpoint's template
// and tokenized, then generated on the batch scheduler, with the text handed back as it comes,
// split into reasoning and answer.

#include "chat_request.hpp"
#include "core/status.hpp"
#include "runtime/batch_scheduler.hpp"
#include "text/chat_template.hpp"
#include "text/text_stream.hpp"
#include "text/tokenizer.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>

namespace cookillm::serve {

struct CompletionEvent {
  // Text, or the end (done) with how it went.
  bool done = false;
  TextDelta delta;
  BatchOutcome outcome;
  bool stopped_by_text = false; // ended on a stop string
};

// One generation's events, from the scheduler's thread to the request's.
class Completion {
public:
  // The next event, waiting at most `wait`; nothing when none came in time.
  std::optional<CompletionEvent> next(std::chrono::milliseconds wait);

  // Ends the generation at its next step.
  void cancel() { cancel_->store(true); }

  int prompt_tokens() const { return prompt_tokens_; }

private:
  friend class ChatService;

  void post(CompletionEvent event);

  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<CompletionEvent> events_;
  std::shared_ptr<std::atomic<bool>> cancel_ = std::make_shared<std::atomic<bool>>(false);
  int prompt_tokens_ = 0;
};

class ChatService {
public:
  // All must outlive the service. `window` is the tokens one request holds, prompt included.
  ChatService(const Tokenizer& tokenizer, const ChatTemplate& chat, BatchScheduler& scheduler,
              int window)
      : tokenizer_(&tokenizer), chat_(&chat), scheduler_(&scheduler), window_(window) {}

  // Renders and tokenizes the request and queues its generation. kInvalidArgument when the
  // template refuses the messages or the prompt leaves no room for max_tokens.
  Result<std::shared_ptr<Completion>> start(const ChatRequest& request);

private:
  const Tokenizer* tokenizer_;
  const ChatTemplate* chat_;
  BatchScheduler* scheduler_;
  int window_;
};

} // namespace cookillm::serve
