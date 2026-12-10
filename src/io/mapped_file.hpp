#pragma once

// A whole file mapped read-only into memory. Pages load on first touch, so mapping a multi-GB shard
// costs nothing until its bytes are read.

#include "core/status.hpp"

#include <cstddef>
#include <span>
#include <string>

namespace cookillm {

class MappedFile {
public:
  MappedFile() = default;

  // Maps `path` with PROT_READ and MAP_PRIVATE. Fails on an empty file, since there is nothing to
  // map. The mapping starts with MADV_RANDOM so reading a header does not pull gigabytes of
  // readahead behind it.
  static Result<MappedFile> open(const std::string& path);

  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  MappedFile(MappedFile&& other) noexcept;
  MappedFile& operator=(MappedFile&& other) noexcept;
  ~MappedFile();

  std::span<const std::byte> bytes() const { return {data_, size_}; }
  std::size_t size() const { return size_; }
  const std::string& path() const { return path_; }

  // Hints that [offset, offset + length) will be read front to back soon (MADV_SEQUENTIAL plus
  // MADV_WILLNEED), for bulk uploads.
  Status advise_sequential(std::size_t offset, std::size_t length) const;

  // Starts reading the pages that hold `ranges` (each inside this mapping) without waiting for
  // them (MADV_WILLNEED), so that the reads that follow find them in memory, and reads of pages
  // not yet in memory overlap rather than wait one after another. Pages already in memory cost a
  // call each; a page shared by several ranges is asked for once.
  Status will_need(std::span<const std::span<const std::byte>> ranges) const;

  // Drops the file's pages: from this mapping (MADV_DONTNEED) and from the page cache where no
  // other mapping holds them (POSIX_FADV_DONTNEED). Later reads load them again from the file.
  // For a file whose bytes have been copied elsewhere, such as weights uploaded to the device.
  Status release() const;

  // Reads the whole file once, front to back, so that its pages are in the page cache and later
  // reads through the mapping find them there. The pages are not mapped by this call, nor locked:
  // the kernel may still evict them under memory pressure.
  Status warm() const;

private:
  void unmap();

  const std::byte* data_ = nullptr;
  std::size_t size_ = 0;
  std::string path_;
};

} // namespace cookillm
