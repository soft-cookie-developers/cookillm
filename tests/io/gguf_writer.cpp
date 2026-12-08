#include "gguf_writer.hpp"

#include <utility>

namespace cookillm::testing {
namespace {

std::uint64_t pad_to(std::uint64_t value, std::uint64_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

} // namespace

std::string gguf_string(const std::string& text) {
  return le_bytes<std::uint64_t>(text.size()) + text;
}

void GgufWriter::add_raw(const std::string& key, std::uint32_t type, const std::string& encoded) {
  metadata_.push_back(gguf_string(key) + le_bytes(type) + encoded);
}

void GgufWriter::add_string(const std::string& key, const std::string& value) {
  add_raw(key, gguf_type::kString, gguf_string(value));
}

void GgufWriter::add_string_array(const std::string& key, const std::vector<std::string>& values) {
  std::string encoded = le_bytes(gguf_type::kString) + le_bytes<std::uint64_t>(values.size());
  for (const std::string& v : values) {
    encoded += gguf_string(v);
  }
  add_raw(key, gguf_type::kArray, encoded);
}

std::uint64_t GgufWriter::next_offset() const {
  if (tensors_.empty()) {
    return 0;
  }
  const Tensor& last = tensors_.back();
  return pad_to(last.natural_offset + last.data.size(), alignment);
}

void GgufWriter::add_tensor(const std::string& name, std::uint32_t type_id,
                            std::vector<std::uint64_t> dims, const std::string& data,
                            std::optional<std::uint64_t> offset) {
  const std::uint64_t natural = next_offset();
  tensors_.push_back({name, type_id, std::move(dims), data, natural, offset.value_or(natural)});
}

std::string GgufWriter::bytes() const {
  std::string out = magic + le_bytes(version) + le_bytes<std::uint64_t>(tensors_.size()) +
                    le_bytes<std::uint64_t>(metadata_.size());
  for (const std::string& kv : metadata_) {
    out += kv;
  }
  for (const Tensor& t : tensors_) {
    out += gguf_string(t.name) + le_bytes<std::uint32_t>(t.dims.size());
    for (const std::uint64_t d : t.dims) {
      out += le_bytes(d);
    }
    out += le_bytes(t.type_id) + le_bytes(t.offset);
  }
  if (tensors_.empty()) {
    return out;
  }
  const std::uint64_t data_offset = pad_to(out.size(), alignment);
  for (const Tensor& t : tensors_) {
    out.resize(data_offset + t.natural_offset, '\0');
    out += t.data;
  }
  return out;
}

} // namespace cookillm::testing
