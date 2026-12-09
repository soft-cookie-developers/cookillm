// The gguf.h getters llama-vocab.cpp and llama_model_loader::get_key call, over metadata the
// caller has already parsed (llama_shim::make_context), in place of ggml's gguf.cpp, which would
// bring ggml's tensor allocation with it. Values are decoded as gguf.cpp decodes them; strings are
// copied once so that the getters can hand out NUL-terminated pointers.

#include "llama-model-loader.h"
#include "llama_shim.hpp"

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

struct gguf_context {
  struct Entry {
    std::string key;
    gguf_type type;
    gguf_type array_type = GGUF_TYPE_COUNT;
    std::uint64_t count = 1;
    const std::byte* data = nullptr;  // a scalar, or an array's first element
    std::vector<std::string> strings; // a string, or an array's strings
  };
  std::vector<Entry> entries;
};

namespace {

std::size_t scalar_size(gguf_type type) {
  switch (type) {
  case GGUF_TYPE_UINT8:
  case GGUF_TYPE_INT8:
  case GGUF_TYPE_BOOL:
    return 1;
  case GGUF_TYPE_UINT16:
  case GGUF_TYPE_INT16:
    return 2;
  case GGUF_TYPE_UINT32:
  case GGUF_TYPE_INT32:
  case GGUF_TYPE_FLOAT32:
    return 4;
  case GGUF_TYPE_UINT64:
  case GGUF_TYPE_INT64:
  case GGUF_TYPE_FLOAT64:
    return 8;
  default:
    return 0;
  }
}

class Reader {
public:
  explicit Reader(std::span<const std::byte> bytes) : bytes_(bytes) {}

  const std::byte* take(std::size_t n) {
    if (n > bytes_.size() - at_) {
      throw std::runtime_error("gguf metadata: a value runs past its bytes");
    }
    const std::byte* p = bytes_.data() + at_;
    at_ += n;
    return p;
  }
  template <typename T> T read() {
    T value;
    std::memcpy(&value, take(sizeof(T)), sizeof(T));
    return value;
  }
  std::string string() {
    const auto n = read<std::uint64_t>();
    const std::byte* p = take(static_cast<std::size_t>(n));
    return std::string(reinterpret_cast<const char*>(p), static_cast<std::size_t>(n));
  }

private:
  std::span<const std::byte> bytes_;
  std::size_t at_ = 0;
};

const gguf_context::Entry& entry(const gguf_context* ctx, int64_t key_id) {
  return ctx->entries.at(static_cast<std::size_t>(key_id));
}

template <typename T> T scalar(const gguf_context* ctx, int64_t key_id, gguf_type type) {
  const gguf_context::Entry& e = entry(ctx, key_id);
  if (e.type != type) {
    throw std::runtime_error("gguf metadata: " + e.key + " is not of the type read");
  }
  T value;
  std::memcpy(&value, e.data, sizeof(T));
  return value;
}

} // namespace

namespace llama_shim {

Context make_context(std::span<const KeyValue> metadata) {
  Context ctx(new gguf_context);
  for (const KeyValue& kv : metadata) {
    gguf_context::Entry e;
    e.key = std::string(kv.key);
    e.type = static_cast<gguf_type>(kv.type);
    Reader reader(kv.encoding);
    if (e.type == GGUF_TYPE_STRING) {
      e.strings.push_back(reader.string());
    } else if (e.type == GGUF_TYPE_ARRAY) {
      e.array_type = static_cast<gguf_type>(reader.read<std::uint32_t>());
      e.count = reader.read<std::uint64_t>();
      if (e.array_type == GGUF_TYPE_STRING) {
        e.strings.reserve(static_cast<std::size_t>(e.count));
        for (std::uint64_t i = 0; i < e.count; ++i) {
          e.strings.push_back(reader.string());
        }
      } else {
        e.data = reader.take(static_cast<std::size_t>(e.count) * scalar_size(e.array_type));
      }
    } else {
      e.data = reader.take(scalar_size(e.type));
    }
    ctx->entries.push_back(std::move(e));
  }
  return ctx;
}

} // namespace llama_shim

void gguf_free(struct gguf_context* ctx) {
  delete ctx;
}

int64_t gguf_get_n_kv(const struct gguf_context* ctx) {
  return static_cast<int64_t>(ctx->entries.size());
}

int64_t gguf_find_key(const struct gguf_context* ctx, const char* key) {
  for (std::size_t i = 0; i < ctx->entries.size(); ++i) {
    if (ctx->entries[i].key == key) {
      return static_cast<int64_t>(i);
    }
  }
  return -1;
}

const char* gguf_get_key(const struct gguf_context* ctx, int64_t key_id) {
  return entry(ctx, key_id).key.c_str();
}

enum gguf_type gguf_get_kv_type(const struct gguf_context* ctx, int64_t key_id) {
  return entry(ctx, key_id).type;
}

enum gguf_type gguf_get_arr_type(const struct gguf_context* ctx, int64_t key_id) {
  const gguf_context::Entry& e = entry(ctx, key_id);
  if (e.type != GGUF_TYPE_ARRAY) {
    throw std::runtime_error("gguf metadata: " + e.key + " is not an array");
  }
  return e.array_type;
}

size_t gguf_get_arr_n(const struct gguf_context* ctx, int64_t key_id) {
  gguf_get_arr_type(ctx, key_id);
  return static_cast<size_t>(entry(ctx, key_id).count);
}

const void* gguf_get_arr_data(const struct gguf_context* ctx, int64_t key_id) {
  if (gguf_get_arr_type(ctx, key_id) == GGUF_TYPE_STRING) {
    throw std::runtime_error("gguf metadata: the data of a string array");
  }
  return entry(ctx, key_id).data;
}

const char* gguf_get_arr_str(const struct gguf_context* ctx, int64_t key_id, size_t i) {
  if (gguf_get_arr_type(ctx, key_id) != GGUF_TYPE_STRING) {
    throw std::runtime_error("gguf metadata: a string of a non-string array");
  }
  return entry(ctx, key_id).strings.at(i).c_str();
}

const char* gguf_get_val_str(const struct gguf_context* ctx, int64_t key_id) {
  const gguf_context::Entry& e = entry(ctx, key_id);
  if (e.type != GGUF_TYPE_STRING) {
    throw std::runtime_error("gguf metadata: " + e.key + " is not a string");
  }
  return e.strings.front().c_str();
}

uint8_t gguf_get_val_u8(const struct gguf_context* ctx, int64_t key_id) {
  return scalar<uint8_t>(ctx, key_id, GGUF_TYPE_UINT8);
}
int8_t gguf_get_val_i8(const struct gguf_context* ctx, int64_t key_id) {
  return scalar<int8_t>(ctx, key_id, GGUF_TYPE_INT8);
}
uint16_t gguf_get_val_u16(const struct gguf_context* ctx, int64_t key_id) {
  return scalar<uint16_t>(ctx, key_id, GGUF_TYPE_UINT16);
}
int16_t gguf_get_val_i16(const struct gguf_context* ctx, int64_t key_id) {
  return scalar<int16_t>(ctx, key_id, GGUF_TYPE_INT16);
}
uint32_t gguf_get_val_u32(const struct gguf_context* ctx, int64_t key_id) {
  return scalar<uint32_t>(ctx, key_id, GGUF_TYPE_UINT32);
}
int32_t gguf_get_val_i32(const struct gguf_context* ctx, int64_t key_id) {
  return scalar<int32_t>(ctx, key_id, GGUF_TYPE_INT32);
}
float gguf_get_val_f32(const struct gguf_context* ctx, int64_t key_id) {
  return scalar<float>(ctx, key_id, GGUF_TYPE_FLOAT32);
}
uint64_t gguf_get_val_u64(const struct gguf_context* ctx, int64_t key_id) {
  return scalar<uint64_t>(ctx, key_id, GGUF_TYPE_UINT64);
}
int64_t gguf_get_val_i64(const struct gguf_context* ctx, int64_t key_id) {
  return scalar<int64_t>(ctx, key_id, GGUF_TYPE_INT64);
}
double gguf_get_val_f64(const struct gguf_context* ctx, int64_t key_id) {
  return scalar<double>(ctx, key_id, GGUF_TYPE_FLOAT64);
}
bool gguf_get_val_bool(const struct gguf_context* ctx, int64_t key_id) {
  return scalar<int8_t>(ctx, key_id, GGUF_TYPE_BOOL) != 0;
}

// llama_model_loader::get_key, as llama.cpp's GGUFMeta reads a key: the stored type must be the
// one T maps to.
namespace {

template <typename T> struct Stored;
template <> struct Stored<bool> {
  static constexpr gguf_type type = GGUF_TYPE_BOOL;
  static bool get(const gguf_context* c, int64_t k) { return gguf_get_val_bool(c, k); }
};
template <> struct Stored<float> {
  static constexpr gguf_type type = GGUF_TYPE_FLOAT32;
  static float get(const gguf_context* c, int64_t k) { return gguf_get_val_f32(c, k); }
};
template <> struct Stored<uint32_t> {
  static constexpr gguf_type type = GGUF_TYPE_UINT32;
  static uint32_t get(const gguf_context* c, int64_t k) { return gguf_get_val_u32(c, k); }
};
template <> struct Stored<int32_t> {
  static constexpr gguf_type type = GGUF_TYPE_INT32;
  static int32_t get(const gguf_context* c, int64_t k) { return gguf_get_val_i32(c, k); }
};
template <> struct Stored<std::string> {
  static constexpr gguf_type type = GGUF_TYPE_STRING;
  static std::string get(const gguf_context* c, int64_t k) { return gguf_get_val_str(c, k); }
};

} // namespace

template <typename T>
bool llama_model_loader::get_key(const std::string& key, T& result, bool required) {
  const int64_t id = gguf_find_key(metadata, key.c_str());
  if (id < 0) {
    if (required) {
      throw std::runtime_error("key not found in model: " + key);
    }
    return false;
  }
  if (gguf_get_kv_type(metadata, id) != Stored<T>::type) {
    throw std::runtime_error("key " + key + " has wrong type " +
                             gguf_type_name(gguf_get_kv_type(metadata, id)) +
                             " but expected type " + gguf_type_name(Stored<T>::type));
  }
  result = Stored<T>::get(metadata, id);
  return true;
}

template bool llama_model_loader::get_key<bool>(const std::string&, bool&, bool);
template bool llama_model_loader::get_key<float>(const std::string&, float&, bool);
template bool llama_model_loader::get_key<uint32_t>(const std::string&, uint32_t&, bool);
template bool llama_model_loader::get_key<int32_t>(const std::string&, int32_t&, bool);
template bool llama_model_loader::get_key<std::string>(const std::string&, std::string&, bool);

const char* gguf_type_name(enum gguf_type type) {
  static const char* const names[] = {"u8",   "i8",  "u16", "i16", "u32", "i32", "f32",
                                      "bool", "str", "arr", "u64", "i64", "f64"};
  return type >= 0 && type < GGUF_TYPE_COUNT ? names[type] : nullptr;
}
