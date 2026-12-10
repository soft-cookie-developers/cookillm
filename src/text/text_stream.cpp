#include "text/text_stream.hpp"

#include <algorithm>
#include <utility>

namespace cookillm {
namespace {

// Bytes at the end of `text` that start a UTF-8 character it does not finish.
std::size_t unfinished_tail(std::string_view text) {
  const std::size_t back = std::min<std::size_t>(text.size(), 3);
  for (std::size_t i = 1; i <= back; ++i) {
    const auto byte = static_cast<unsigned char>(text[text.size() - i]);
    if ((byte & 0xC0) == 0x80) {
      continue; // a continuation byte: look further back for the lead
    }
    const std::size_t length = byte >= 0xF0 ? 4 : byte >= 0xE0 ? 3 : byte >= 0xC0 ? 2 : 1;
    return length > i ? i : 0;
  }
  return 0;
}

// The longest end of `text` that begins one of `marks` without holding all of it.
std::size_t partial_mark(std::string_view text, const std::vector<std::string_view>& marks) {
  std::size_t longest = 0;
  for (const std::string_view mark : marks) {
    for (std::size_t n = std::min(text.size(), mark.size() - 1); n > longest; --n) {
      if (text.substr(text.size() - n) == mark.substr(0, n)) {
        longest = n;
        break;
      }
    }
  }
  return longest;
}

} // namespace

TextStream::TextStream(Piece piece, TextStreamOptions options)
    : piece_(std::move(piece)), options_(std::move(options)),
      reasoning_(options_.starts_in_reasoning && !options_.think_end.empty()) {
  std::erase_if(options_.stop, [](const std::string& s) { return s.empty(); });
}

bool TextStream::opens_reasoning(std::string_view prompt, const TextStreamOptions& options) {
  if (options.think_start.empty() || options.think_end.empty()) {
    return false;
  }
  const std::size_t start = prompt.rfind(options.think_start);
  if (start == std::string_view::npos) {
    return false;
  }
  const std::size_t end = prompt.rfind(options.think_end);
  return end == std::string_view::npos || end < start;
}

Result<TextDelta> TextStream::push(std::int32_t id) {
  TextDelta out;
  if (stopped_) {
    return out;
  }
  std::string text;
  COOKILLM_ASSIGN_OR_RETURN(text, piece_(id));
  bytes_ += text;
  const std::size_t tail = unfinished_tail(bytes_);
  pending_.append(bytes_, 0, bytes_.size() - tail);
  bytes_.erase(0, bytes_.size() - tail);
  drain(out);
  return out;
}

void TextStream::drain(TextDelta& out) {
  while (!pending_.empty() && !stopped_) {
    if (reasoning_) {
      const std::size_t end = pending_.find(options_.think_end);
      if (end == std::string::npos) {
        const std::size_t hold = partial_mark(pending_, {options_.think_end});
        out.reasoning.append(pending_, 0, pending_.size() - hold);
        pending_.erase(0, pending_.size() - hold);
        return;
      }
      out.reasoning.append(pending_, 0, end);
      pending_.erase(0, end + options_.think_end.size());
      reasoning_ = false;
      continue;
    }
    // The answer: the first stop string or opening tag, whichever comes first.
    std::size_t first = std::string::npos;
    std::size_t first_length = 0;
    bool is_stop = false;
    for (const std::string& stop : options_.stop) {
      const std::size_t at = pending_.find(stop);
      if (at < first) {
        first = at;
        first_length = stop.size();
        is_stop = true;
      }
    }
    if (!options_.think_start.empty() && !options_.think_end.empty()) {
      const std::size_t at = pending_.find(options_.think_start);
      if (at < first) {
        first = at;
        first_length = options_.think_start.size();
        is_stop = false;
      }
    }
    if (first == std::string::npos) {
      std::vector<std::string_view> marks(options_.stop.begin(), options_.stop.end());
      if (!options_.think_start.empty() && !options_.think_end.empty()) {
        marks.push_back(options_.think_start);
      }
      const std::size_t hold = partial_mark(pending_, marks);
      out.content.append(pending_, 0, pending_.size() - hold);
      pending_.erase(0, pending_.size() - hold);
      return;
    }
    out.content.append(pending_, 0, first);
    if (is_stop) {
      stopped_ = true;
      pending_.clear();
      bytes_.clear();
      return;
    }
    pending_.erase(0, first + first_length);
    reasoning_ = true;
  }
}

TextDelta TextStream::finish() {
  TextDelta out;
  if (stopped_) {
    return out;
  }
  // What was held back for a mark that never completed is text after all.
  pending_ += bytes_;
  bytes_.clear();
  (reasoning_ ? out.reasoning : out.content) += pending_;
  pending_.clear();
  return out;
}

} // namespace cookillm
