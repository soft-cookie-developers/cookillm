#include "io/mapped_file.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace cookillm {
namespace {

Status errno_status(const std::string& what, const std::string& path) {
  const int saved = errno;
  return Status(StatusCode::kIoError, what + " " + path + ": " + std::strerror(saved));
}

// Closes a descriptor on scope exit. The mapping stays valid after close.
class FdGuard {
public:
  explicit FdGuard(int fd) : fd_(fd) {}
  FdGuard(const FdGuard&) = delete;
  FdGuard& operator=(const FdGuard&) = delete;
  ~FdGuard() {
    if (fd_ >= 0) {
      ::close(fd_);
    }
  }

private:
  int fd_;
};

} // namespace

Result<MappedFile> MappedFile::open(const std::string& path) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    return errno_status("cannot open", path);
  }
  FdGuard guard(fd);

  struct stat info{};
  if (::fstat(fd, &info) != 0) {
    return errno_status("cannot stat", path);
  }
  if (!S_ISREG(info.st_mode)) {
    return Status(StatusCode::kIoError, path + " is not a regular file");
  }
  if (info.st_size == 0) {
    return Status(StatusCode::kIoError, path + " is empty");
  }
  const auto size = static_cast<std::size_t>(info.st_size);

  void* addr = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
  if (addr == MAP_FAILED) {
    return errno_status("cannot map", path);
  }
  if (::madvise(addr, size, MADV_RANDOM) != 0) {
    Status status = errno_status("madvise(MADV_RANDOM) failed on", path);
    ::munmap(addr, size);
    return status;
  }

  MappedFile file;
  file.data_ = static_cast<const std::byte*>(addr);
  file.size_ = size;
  file.path_ = path;
  return file;
}

MappedFile::MappedFile(MappedFile&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)),
      path_(std::move(other.path_)) {}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
  if (this != &other) {
    unmap();
    data_ = std::exchange(other.data_, nullptr);
    size_ = std::exchange(other.size_, 0);
    path_ = std::move(other.path_);
  }
  return *this;
}

MappedFile::~MappedFile() {
  unmap();
}

Status MappedFile::advise_sequential(std::size_t offset, std::size_t length) const {
  if (offset > size_ || length > size_ - offset) {
    return Status(StatusCode::kOutOfRange, "advise range exceeds the size of " + path_);
  }
  if (length == 0) {
    return Status::ok();
  }
  // madvise needs a page-aligned start; widen the range down to the page boundary.
  const auto page = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
  const std::size_t aligned = offset - offset % page;
  void* start = const_cast<std::byte*>(data_ + aligned);
  const std::size_t span = length + (offset - aligned);
  if (::madvise(start, span, MADV_SEQUENTIAL) != 0 || ::madvise(start, span, MADV_WILLNEED) != 0) {
    return errno_status("madvise failed on", path_);
  }
  return Status::ok();
}

Status MappedFile::will_need(std::span<const std::span<const std::byte>> ranges) const {
  const auto page = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
  std::vector<std::size_t> pages;
  for (const std::span<const std::byte> range : ranges) {
    if (range.data() < data_ || range.size() > size_ ||
        static_cast<std::size_t>(range.data() - data_) > size_ - range.size()) {
      return Status(StatusCode::kOutOfRange, "will_need: a range outside " + path_);
    }
    if (range.empty()) {
      continue;
    }
    const auto first = static_cast<std::size_t>(range.data() - data_);
    for (std::size_t p = first / page; p <= (first + range.size() - 1) / page; ++p) {
      pages.push_back(p);
    }
  }
  std::sort(pages.begin(), pages.end());
  pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
  for (const std::size_t p : pages) {
    void* start = const_cast<std::byte*>(data_ + p * page);
    const std::size_t length = std::min(page, size_ - p * page);
    if (::madvise(start, length, MADV_WILLNEED) != 0) {
      return errno_status("madvise(MADV_WILLNEED) failed on", path_);
    }
  }
  return Status::ok();
}

Status MappedFile::release() const {
  if (data_ == nullptr) {
    return Status::ok();
  }
  if (::madvise(const_cast<std::byte*>(data_), size_, MADV_DONTNEED) != 0) {
    return errno_status("madvise(MADV_DONTNEED) failed on", path_);
  }
  const int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    return errno_status("cannot open", path_);
  }
  FdGuard guard(fd);
  // posix_fadvise returns the error rather than setting errno.
  if (const int error = ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); error != 0) {
    errno = error;
    return errno_status("posix_fadvise(POSIX_FADV_DONTNEED) failed on", path_);
  }
  return Status::ok();
}

Status MappedFile::warm() const {
  const int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    return errno_status("cannot open", path_);
  }
  FdGuard guard(fd);
  if (const int error = ::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL); error != 0) {
    errno = error;
    return errno_status("posix_fadvise(POSIX_FADV_SEQUENTIAL) failed on", path_);
  }
  std::vector<std::byte> buffer(std::size_t{16} << 20);
  for (std::size_t done = 0; done < size_;) {
    const ssize_t got =
        ::pread(fd, buffer.data(), std::min(buffer.size(), size_ - done), static_cast<off_t>(done));
    if (got < 0 && errno == EINTR) {
      continue;
    }
    if (got <= 0) {
      return got < 0 ? errno_status("cannot read", path_)
                     : Status(StatusCode::kIoError, path_ + " ended early");
    }
    done += static_cast<std::size_t>(got);
  }
  return Status::ok();
}

void MappedFile::unmap() {
  if (data_ != nullptr) {
    // munmap only fails for an invalid range, which this class never produces.
    if (::munmap(const_cast<std::byte*>(data_), size_) != 0) {
      std::fprintf(stderr, "cookillm: munmap of %s failed: %s\n", path_.c_str(),
                   std::strerror(errno));
    }
  }
  data_ = nullptr;
  size_ = 0;
}

} // namespace cookillm
