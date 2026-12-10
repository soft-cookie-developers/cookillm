#include "core/allocator.hpp"
#include "runtime/recording_cache.hpp"

#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

// A backend that records by counting: a recording remembers its shape, replay logs it.
class CountingBackend final : public Backend {
public:
  struct Tape final : Recording {
    explicit Tape(int recorded) : shape(recorded) {}
    int shape;
  };

  Device device() const override { return Device::kHost; }
  Allocator& allocator() override { return allocator_; }
  Status synchronize() override { return Status::ok(); }
  Status copy_to_device(void*, const void*, std::size_t) override { return Status::ok(); }
  Status copy_to_host(void*, const void*, std::size_t) override { return Status::ok(); }
  Status fill_zero(void*, std::size_t) override { return Status::ok(); }
  Status copy_on_device(void*, const void*, std::size_t) override { return Status::ok(); }
  bool can_record() const override { return recordable; }
  Result<std::unique_ptr<Recording>> record(const std::function<Status()>&) override {
    ++records;
    return std::unique_ptr<Recording>(std::make_unique<Tape>(current));
  }
  Status replay(const Recording& recording) override {
    replayed.push_back(static_cast<const Tape&>(recording).shape);
    return Status::ok();
  }

  bool recordable = true;
  int current = 0;
  int records = 0;
  std::vector<int> replayed;

private:
  HostAllocator allocator_;
};

// Runs shape `shape` once; returns whether it ran directly.
bool step(RecordingCache<int>& cache, CountingBackend& backend, int shape) {
  backend.current = shape;
  bool direct = false;
  EXPECT_TRUE(cache
                  .run(backend, shape,
                       [&] {
                         direct = true;
                         return Status::ok();
                       })
                  .is_ok());
  return direct;
}

TEST(RecordingCache, RecordsAShapeOnItsSecondSighting) {
  CountingBackend backend;
  RecordingCache<int> cache(4);
  EXPECT_TRUE(step(cache, backend, 7));
  EXPECT_EQ(backend.records, 0);
  step(cache, backend, 7);
  EXPECT_EQ(backend.records, 1);
  step(cache, backend, 7);
  EXPECT_EQ(backend.records, 1);
  EXPECT_EQ(backend.replayed, (std::vector<int>{7, 7}));
}

TEST(RecordingCache, KeepsAtMostItsCapacityAndForgetsTheLeastRecentlyUsed) {
  CountingBackend backend;
  RecordingCache<int> cache(2);
  for (const int shape : {1, 1, 2, 2, 1, 3, 3}) {
    step(cache, backend, shape);
  }
  // Recording 3 took the place of 2, the one least recently used.
  EXPECT_EQ(cache.recordings(), 2u);
  backend.replayed.clear();
  step(cache, backend, 1);
  EXPECT_EQ(backend.replayed, (std::vector<int>{1}));
  EXPECT_TRUE(step(cache, backend, 2)); // forgotten: seen afresh
}

TEST(RecordingCache, RemembersABoundedNumberOfShapes) {
  CountingBackend backend;
  RecordingCache<int> cache(1);
  for (int shape = 0; shape < 100; ++shape) {
    EXPECT_TRUE(step(cache, backend, shape));
  }
  EXPECT_EQ(cache.shapes(), RecordingCache<int>::kSightingsPerRecording);
  EXPECT_EQ(backend.records, 0);
}

TEST(RecordingCache, RunsDirectlyWhereItCannotRecord) {
  CountingBackend backend;
  backend.recordable = false;
  RecordingCache<int> cache(4);
  for (int i = 0; i < 3; ++i) {
    EXPECT_TRUE(step(cache, backend, 5));
  }
  RecordingCache<int> none(0);
  backend.recordable = true;
  EXPECT_TRUE(step(none, backend, 5));
  EXPECT_TRUE(step(none, backend, 5));
  EXPECT_EQ(backend.records, 0);
}

} // namespace
} // namespace cookillm
