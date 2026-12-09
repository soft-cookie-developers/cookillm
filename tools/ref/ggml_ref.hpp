#pragma once

// Helpers shared by the programs that write references from llama.cpp's own CUDA kernels
// (mmvq_llamacpp.cpp, mmq_llamacpp.cpp): the checkpoint's tensors, activations, running a ggml
// graph and writing .npy files. Each program reports a failure through its own fail().

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace ggml_ref {

[[noreturn]] void fail(const std::string& what);

inline void write_npy_f32(const std::filesystem::path& path, const std::vector<int64_t>& shape,
                          const std::vector<float>& values) {
  std::ostringstream dict;
  dict << "{'descr': '<f4', 'fortran_order': False, 'shape': (";
  for (int64_t extent : shape) {
    dict << extent << ", ";
  }
  dict << "), }";
  std::string header = dict.str();
  // magic (6) + version (2) + header length (2) + header, padded to 64 bytes with a final newline
  const std::size_t unpadded = 10 + header.size() + 1;
  header.append((64 - unpadded % 64) % 64, ' ');
  header.push_back('\n');
  std::ofstream out(path, std::ios::binary);
  out.write("\x93NUMPY\x01\x00", 8);
  const uint16_t length = static_cast<uint16_t>(header.size());
  out.write(reinterpret_cast<const char*>(&length), 2);
  out.write(header.data(), static_cast<std::streamsize>(header.size()));
  out.write(reinterpret_cast<const char*>(values.data()),
            static_cast<std::streamsize>(values.size() * sizeof(float)));
  if (!out) {
    fail("cannot write " + path.string());
  }
}

// Normal activations, with one block of 32 zeros and one block a hundred times larger in the
// first row, so the q8_1 scale meets zero and a wide range.
inline std::vector<float> activations(int64_t rows, int64_t cols, uint32_t seed) {
  std::mt19937 gen(seed);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<float> x(static_cast<std::size_t>(rows * cols));
  for (float& v : x) {
    v = normal(gen);
  }
  for (int64_t i = 32; i < 64 && i < cols; ++i) {
    x[i] = 0.0f;
  }
  for (int64_t i = 64; i < 96 && i < cols; ++i) {
    x[i] *= 100.0f;
  }
  return x;
}

struct Tensor {
  std::string name;
  ggml_type type = GGML_TYPE_F32;
  int64_t ne[3] = {1, 1, 1};
  std::size_t file_offset = 0;
  std::size_t row_bytes = 0;
};

inline std::vector<uint8_t> read_bytes(const std::string& path, std::size_t offset,
                                       std::size_t count) {
  std::ifstream in(path, std::ios::binary);
  in.seekg(static_cast<std::streamoff>(offset));
  std::vector<uint8_t> bytes(count);
  in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(count));
  if (!in) {
    fail("cannot read " + std::to_string(count) + " bytes at " + std::to_string(offset));
  }
  return bytes;
}

// Runs the one-node graph of `out` on the backend and returns its float values.
inline std::vector<float> compute(ggml_backend_t backend, ggml_context* ctx, ggml_tensor* out) {
  ggml_cgraph* graph = ggml_new_graph(ctx);
  ggml_build_forward_expand(graph, out);
  if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
    fail("graph compute failed");
  }
  std::vector<float> values(static_cast<std::size_t>(ggml_nelements(out)));
  ggml_backend_tensor_get(out, values.data(), 0, values.size() * sizeof(float));
  return values;
}

inline ggml_context* new_context() {
  ggml_init_params params{ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true};
  return ggml_init(params);
}

inline std::string json_list(const std::vector<int64_t>& values) {
  std::string s = "[";
  for (std::size_t i = 0; i < values.size(); ++i) {
    s += (i ? ", " : "") + std::to_string(values[i]);
  }
  return s + "]";
}

// The checkpoint's tensors by name, sorted, with their file offsets.
struct Checkpoint {
  gguf_context* gguf = nullptr;
  ggml_context* meta = nullptr;
  std::vector<Tensor> tensors;
};

inline Checkpoint open_checkpoint(const std::string& gguf_path) {
  Checkpoint c;
  gguf_init_params params{true, &c.meta};
  c.gguf = gguf_init_from_file(gguf_path.c_str(), params);
  if (c.gguf == nullptr) {
    fail("cannot open " + gguf_path);
  }
  for (int64_t i = 0; i < gguf_get_n_tensors(c.gguf); ++i) {
    Tensor t;
    t.name = gguf_get_tensor_name(c.gguf, i);
    t.type = gguf_get_tensor_type(c.gguf, i);
    const ggml_tensor* info = ggml_get_tensor(c.meta, t.name.c_str());
    for (int d = 0; d < 3; ++d) {
      t.ne[d] = info->ne[d];
    }
    t.file_offset = gguf_get_data_offset(c.gguf) + gguf_get_tensor_offset(c.gguf, i);
    t.row_bytes = ggml_row_size(t.type, t.ne[0]);
    c.tensors.push_back(t);
  }
  std::sort(c.tensors.begin(), c.tensors.end(),
            [](const Tensor& a, const Tensor& b) { return a.name < b.name; });
  return c;
}

inline void close_checkpoint(Checkpoint& c) {
  gguf_free(c.gguf);
  ggml_free(c.meta);
}

// The upper-case name of a block type, as file names and manifests spell it.
inline std::string upper_name(ggml_type type) {
  std::string name = ggml_type_name(type);
  for (char& c : name) {
    c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  }
  return name;
}

} // namespace ggml_ref
