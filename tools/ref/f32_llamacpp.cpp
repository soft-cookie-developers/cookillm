// Reference for f32_matmul: llama.cpp's own products of the checkpoint's BF16 and F32 weight
// matrices with float activations, run on the GPU through the public ggml API of the llama.cpp
// build named in host.env.
//
// For every shape of BF16 or F32 weight matrix in the checkpoint (the embedding tables and the
// short convolution kernels aside), takes the first tensor of that type and shape by name and
// multiplies all its rows with random float activations through ggml_mul_mat, for column counts
// past the 16 below which llama.cpp runs its own MMVF and MMF kernels on this GPU, so that it runs
// cuBLAS. The whole matrix is used because cuBLAS picks its algorithm from the shape.
//
// Writes into <out_dir>, per type and shape, under the stem <TYPE>.c<cols>.r<rows>:
//   <stem>.json                  tensor name, rows, cols and column counts
//   <stem>.n<N>.{x,out}.npy      float32 [N, cols] and [N, rows]
//
// usage: f32_llamacpp <first .gguf file> <out_dir>

#include "ggml-cuda.h"
#include "ggml_ref.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include <cuda_runtime.h>

[[noreturn]] void ggml_ref::fail(const std::string& what) {
  std::fprintf(stderr, "f32_llamacpp: %s\n", what.c_str());
  std::exit(1);
}

namespace {

using ggml_ref::activations;
using ggml_ref::compute;
using ggml_ref::fail;
using ggml_ref::json_list;
using ggml_ref::new_context;
using ggml_ref::read_bytes;
using ggml_ref::Tensor;
using ggml_ref::write_npy_f32;

// Column counts past MMF's 16 (ggml_cuda_should_use_mmf), up to a prompt step.
const std::vector<int64_t> kCounts = {17, 130, 512};
// Rows of fewer values are the convolution kernels, not matrices of a product.
constexpr int64_t kMinCols = 128;

bool is_matrix(const Tensor& t) {
  const std::string table = "token_embd.weight";
  const bool embedding = t.name.size() >= table.size() &&
                         t.name.compare(t.name.size() - table.size(), table.size(), table) == 0;
  return (t.type == GGML_TYPE_BF16 || t.type == GGML_TYPE_F32) && t.ne[2] == 1 && t.ne[1] > 1 &&
         t.ne[0] >= kMinCols && !embedding;
}

std::vector<float> product(ggml_backend_t backend, const Tensor& t,
                           const std::vector<uint8_t>& weights, const std::vector<float>& x,
                           int64_t ncols) {
  ggml_context* ctx = new_context();
  ggml_tensor* w = ggml_new_tensor_2d(ctx, t.type, t.ne[0], t.ne[1]);
  ggml_tensor* in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, t.ne[0], ncols);
  ggml_tensor* out = ggml_mul_mat(ctx, w, in);
  ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
  ggml_backend_tensor_set(w, weights.data(), 0, weights.size());
  ggml_backend_tensor_set(in, x.data(), 0, x.size() * sizeof(float));
  std::vector<float> values = compute(backend, ctx, out);
  ggml_backend_buffer_free(buffer);
  ggml_free(ctx);
  return values;
}

} // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: f32_llamacpp <first .gguf file> <out_dir>\n");
    return 2;
  }
  const std::string gguf_path = argv[1];
  const std::filesystem::path out_dir = argv[2];
  std::filesystem::create_directories(out_dir);

  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || prop.major != 8 || prop.minor != 6) {
    fail("the column counts here follow the dispatch for compute capability 8.6");
  }

  ggml_ref::Checkpoint checkpoint = ggml_ref::open_checkpoint(gguf_path);
  std::map<std::tuple<ggml_type, int64_t, int64_t>, Tensor> first;
  for (const Tensor& t : checkpoint.tensors) {
    if (is_matrix(t)) {
      first.emplace(std::tuple(t.type, t.ne[0], t.ne[1]), t);
    }
  }

  ggml_backend_t backend = ggml_backend_cuda_init(0);
  if (backend == nullptr) {
    fail("no CUDA backend");
  }

  for (const auto& [key, t] : first) {
    const int64_t cols = t.ne[0];
    const int64_t rows = t.ne[1];
    const std::string stem =
        ggml_ref::upper_name(t.type) + ".c" + std::to_string(cols) + ".r" + std::to_string(rows);
    const std::vector<uint8_t> weights =
        read_bytes(gguf_path, t.file_offset, static_cast<std::size_t>(rows) * t.row_bytes);
    for (int64_t n : kCounts) {
      const std::vector<float> x =
          activations(n, cols, 5000u + static_cast<uint32_t>(n + rows + cols));
      const std::vector<float> out = product(backend, t, weights, x, n);
      const std::string case_stem = stem + ".n" + std::to_string(n);
      write_npy_f32(out_dir / (case_stem + ".x.npy"), {n, cols}, x);
      write_npy_f32(out_dir / (case_stem + ".out.npy"), {n, rows}, out);
    }
    std::ostringstream manifest;
    manifest << "{\n \"type\": \"" << ggml_ref::upper_name(t.type) << "\",\n \"stem\": \"" << stem
             << "\",\n \"tensor\": \"" << t.name << "\",\n \"cols\": " << cols
             << ",\n \"rows\": " << rows << ",\n \"n\": " << json_list(kCounts) << "\n}\n";
    std::ofstream(out_dir / (stem + ".json")) << manifest.str();
    std::printf("%s: %s\n", stem.c_str(), t.name.c_str());
  }

  ggml_backend_free(backend);
  ggml_ref::close_checkpoint(checkpoint);
  return 0;
}
