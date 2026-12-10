#pragma once

// Which steps a session records and replays (Backend::record). A step shape seen once runs
// directly: recording costs more than one run, and most one-off shapes (a prompt's last, partial
// run) never come back. On its second sighting the shape is recorded, and replayed from then on.
// At most `capacity` recordings are kept, and at most kSightingsPerRecording times as many shapes
// are remembered; past either bound the least recently used goes.

#include "core/backend.hpp"
#include "core/status.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>

namespace cookillm {

template <typename Key> class RecordingCache {
public:
  static constexpr std::size_t kSightingsPerRecording = 4;

  // `capacity` 0 never records.
  explicit RecordingCache(std::size_t capacity) : capacity_(capacity) {}

  // Queues the step of shape `key`, whose work `enqueue` queues: replayed, recorded then replayed,
  // or queued directly. A backend that cannot record always queues directly. Forgetting a shape
  // destroys its recording, so the backend must be done with the work queued before this call.
  Status run(Backend& backend, const Key& key, const std::function<Status()>& enqueue) {
    if (!backend.can_record() || capacity_ == 0) {
      return enqueue();
    }
    const std::uint64_t now = ++clock_;
    auto found = entries_.find(key);
    if (found == entries_.end()) {
      forget_one_if_full(entries_.size() >= capacity_ * kSightingsPerRecording, false);
      entries_.emplace(key, Entry{nullptr, now});
      return enqueue();
    }
    Entry& entry = found->second;
    entry.used = now;
    if (entry.recording == nullptr) {
      // Second sighting: room for one more recording first, never this shape's own entry.
      if (recordings_ >= capacity_) {
        forget_one_if_full(true, true, &found->first);
      }
      Result<std::unique_ptr<Recording>> recorded = backend.record(enqueue);
      COOKILLM_RETURN_IF_ERROR(recorded.status());
      entry.recording = std::move(recorded).value();
      ++recordings_;
    }
    return backend.replay(*entry.recording);
  }

  std::size_t recordings() const { return recordings_; }
  std::size_t shapes() const { return entries_.size(); }

private:
  struct Entry {
    std::unique_ptr<Recording> recording;
    std::uint64_t used = 0;
  };

  // When `full`, drops the least recently used entry (only among recorded ones when
  // `recorded_only`), never `keep`.
  void forget_one_if_full(bool full, bool recorded_only, const Key* keep = nullptr) {
    if (!full) {
      return;
    }
    auto oldest = entries_.end();
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if ((recorded_only && it->second.recording == nullptr) ||
          (keep != nullptr && !(it->first < *keep) && !(*keep < it->first))) {
        continue;
      }
      if (oldest == entries_.end() || it->second.used < oldest->second.used) {
        oldest = it;
      }
    }
    if (oldest == entries_.end()) {
      return;
    }
    if (oldest->second.recording != nullptr) {
      --recordings_;
    }
    entries_.erase(oldest);
  }

  std::size_t capacity_;
  std::map<Key, Entry> entries_;
  std::size_t recordings_ = 0;
  std::uint64_t clock_ = 0;
};

} // namespace cookillm
