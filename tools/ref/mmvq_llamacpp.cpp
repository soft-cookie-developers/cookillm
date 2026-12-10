// Reference for ggml_matvec and ggml_matvec_experts: llama.cpp's own CUDA matrix-vector kernels
// (MMVQ) run on real rows of the GGUF checkpoint, through the public ggml API of the llama.cpp
// build named in host.env.
//
// For every block type and row length in the checkpoint, takes the first tensor of that type and
// row length by name and multiplies its first kRows rows with random float activations through
// ggml_mul_mat, once for each column count that llama.cpp sends to MMVQ on this GPU. The row
// length matters because MMVQ lays out its threads by the blocks in a row. For every type and row
// length that also has 3D expert tensors, takes the first of those, cuts kExperts experts of
// kExpertRows rows each out of it, and multiplies them through ggml_mul_mat_id with kSlots experts
// per token, for each token count that llama.cpp sends to MMVQ, with the activations shared by the
// slots (one row per token) and with one activation row per slot.
//
// Each product is also run as the first half of a SwiGLU feed-forward, silu(gate) * up through
// ggml_swiglu_split, which llama.cpp fuses into one MMVQ kernel where it can: gate the rows above,
// up the next kRows rows (or, for experts, rows kExpertRows to 2 * kExpertRows of the same
// experts), on the same activations.
//
// The column and token counts follow llama.cpp's dispatch for an RTX 3090 (compute capability
// 8.6), from ggml/src/ggml-cuda/ggml-cuda.cu, mmvq.cu and mmq-few.cu at the commit in host.env:
// above them it runs a matrix kernel instead, which is not what this reference is for. The program
// refuses to run on another device.
//
// Writes into <out_dir>, per type and row length, under the stem <TYPE>.c<cols>:
//   <stem>.json                   tensor names, rows, experts, and the cases below
//   <stem>.plain.n<N>.x.npy       float32 [N, cols]          activations
//   <stem>.plain.n<N>.out.npy     float32 [N, kRows]         llama.cpp's result
//   <stem>.experts.in<I>.t<T>.x.npy    float32 [T, I, cols]
//   <stem>.experts.in<I>.t<T>.out.npy  float32 [T, kSlots, kExpertRows]
//   <stem>.glu.n<N>.{x,out}.npy, <stem>.experts_glu.in<I>.t<T>.{x,out}.npy   the SwiGLU forms
// The expert ids of each case are in the manifest.
//
// usage: mmvq_llamacpp <first .gguf file> <out_dir>

#include "ggml-cuda.h"
#include "ggml_ref.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

[[noreturn]] void ggml_ref::fail(const std::string& what) {
  std::fprintf(stderr, "mmvq_llamacpp: %s\n", what.c_str());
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

constexpr int64_t kRows = 37; // odd, so blocks of two rows end on a partial block
// Rows per expert: whole blocks of rows. For one token llama.cpp bounds the expert kernel's writes
// by the size of the whole output rather than by the rows of one expert, so a partial last block
// of rows would spill into the next expert's rows; real expert matrices never have one.
constexpr int64_t kExpertRows = 36;
constexpr int64_t kExperts = 4; // experts cut out of the expert tensor
constexpr int64_t kSlots = 3;   // experts used per token
constexpr int kMaxCols = 8;     // MMVQ_MAX_BATCH_SIZE

// Columns of a plain product that llama.cpp gives to MMVQ on compute capability 8.6. Few-row MMQ
// (ggml_cuda_mmq_few_min_ncols) takes over from a per-type column count when the row holds at
// least 8 super-blocks of 256; the types it has no decoder for stay with MMVQ up to 8 columns.
int plain_max_cols(ggml_type type, int64_t cols) {
  if (cols < 8 * 256) {
    return kMaxCols;
  }
  switch (type) {
  case GGML_TYPE_Q5_K:
    return 2;
  case GGML_TYPE_Q4_K:
  case GGML_TYPE_Q6_K:
    return 3;
  case GGML_TYPE_Q8_0:
  case GGML_TYPE_IQ3_S:
    return 4;
  case GGML_TYPE_IQ4_XS:
    return 5;
  default:
    return kMaxCols;
  }
}

// Tokens of an expert product that llama.cpp gives to MMVQ on Turing and later before Ada
// (get_mmvq_mmid_max_batch_turing_plus).
int experts_max_tokens(ggml_type type) {
  switch (type) {
  case GGML_TYPE_IQ2_S:
  case GGML_TYPE_IQ3_XXS:
    return 7;
  case GGML_TYPE_IQ3_S:
    return 6;
  default:
    return kMaxCols;
  }
}

std::vector<float> plain_product(ggml_backend_t backend, const Tensor& t,
                                 const std::vector<uint8_t>& weights, const std::vector<float>& x,
                                 int64_t ncols) {
  ggml_context* ctx = new_context();
  ggml_tensor* w = ggml_new_tensor_2d(ctx, t.type, t.ne[0], kRows);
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

// silu(x times gate transposed) * (x times up transposed), with the gate rows first in `weights`
// and the up rows after them.
std::vector<float> plain_glu(ggml_backend_t backend, const Tensor& t,
                             const std::vector<uint8_t>& weights, const std::vector<float>& x,
                             int64_t ncols) {
  ggml_context* ctx = new_context();
  ggml_tensor* gate_w = ggml_new_tensor_2d(ctx, t.type, t.ne[0], kRows);
  ggml_tensor* up_w = ggml_new_tensor_2d(ctx, t.type, t.ne[0], kRows);
  ggml_tensor* in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, t.ne[0], ncols);
  ggml_tensor* out =
      ggml_swiglu_split(ctx, ggml_mul_mat(ctx, gate_w, in), ggml_mul_mat(ctx, up_w, in));
  ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
  const std::size_t half = weights.size() / 2;
  ggml_backend_tensor_set(gate_w, weights.data(), 0, half);
  ggml_backend_tensor_set(up_w, weights.data() + half, 0, half);
  ggml_backend_tensor_set(in, x.data(), 0, x.size() * sizeof(float));
  std::vector<float> values = compute(backend, ctx, out);
  ggml_backend_buffer_free(buffer);
  ggml_free(ctx);
  return values;
}

std::vector<float> experts_product(ggml_backend_t backend, const Tensor& t,
                                   const std::vector<uint8_t>& weights, const std::vector<float>& x,
                                   const std::vector<int32_t>& ids, int64_t n_in, int64_t tokens) {
  ggml_context* ctx = new_context();
  ggml_tensor* w = ggml_new_tensor_3d(ctx, t.type, t.ne[0], kExpertRows, kExperts);
  ggml_tensor* in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, t.ne[0], n_in, tokens);
  ggml_tensor* id = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kSlots, tokens);
  ggml_tensor* out = ggml_mul_mat_id(ctx, w, in, id);
  ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
  ggml_backend_tensor_set(w, weights.data(), 0, weights.size());
  ggml_backend_tensor_set(in, x.data(), 0, x.size() * sizeof(float));
  ggml_backend_tensor_set(id, ids.data(), 0, ids.size() * sizeof(int32_t));
  std::vector<float> values = compute(backend, ctx, out);
  ggml_backend_buffer_free(buffer);
  ggml_free(ctx);
  return values;
}

// The SwiGLU form of experts_product, with gate and up experts of the same shape.
std::vector<float> experts_glu(ggml_backend_t backend, const Tensor& t,
                               const std::vector<uint8_t>& gate_weights,
                               const std::vector<uint8_t>& up_weights, const std::vector<float>& x,
                               const std::vector<int32_t>& ids, int64_t n_in, int64_t tokens) {
  ggml_context* ctx = new_context();
  ggml_tensor* gate_w = ggml_new_tensor_3d(ctx, t.type, t.ne[0], kExpertRows, kExperts);
  ggml_tensor* up_w = ggml_new_tensor_3d(ctx, t.type, t.ne[0], kExpertRows, kExperts);
  ggml_tensor* in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, t.ne[0], n_in, tokens);
  ggml_tensor* id = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kSlots, tokens);
  ggml_tensor* out = ggml_swiglu_split(ctx, ggml_mul_mat_id(ctx, gate_w, in, id),
                                       ggml_mul_mat_id(ctx, up_w, in, id));
  ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
  ggml_backend_tensor_set(gate_w, gate_weights.data(), 0, gate_weights.size());
  ggml_backend_tensor_set(up_w, up_weights.data(), 0, up_weights.size());
  ggml_backend_tensor_set(in, x.data(), 0, x.size() * sizeof(float));
  ggml_backend_tensor_set(id, ids.data(), 0, ids.size() * sizeof(int32_t));
  std::vector<float> values = compute(backend, ctx, out);
  ggml_backend_buffer_free(buffer);
  ggml_free(ctx);
  return values;
}

} // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: mmvq_llamacpp <first .gguf file> <out_dir>\n");
    return 2;
  }
  const std::string gguf_path = argv[1];
  const std::filesystem::path out_dir = argv[2];
  std::filesystem::create_directories(out_dir);

  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || prop.major != 8 || prop.minor != 6) {
    fail("the dispatch tables here are for compute capability 8.6");
  }

  ggml_ref::Checkpoint checkpoint = ggml_ref::open_checkpoint(gguf_path);

  // First tensor of each block type and row length by name, and first 3D tensor of each.
  using Key = std::pair<ggml_type, int64_t>;
  std::map<Key, Tensor> first;
  std::map<Key, Tensor> first_3d;
  for (const Tensor& t : checkpoint.tensors) {
    if (t.type == GGML_TYPE_F32 || t.type == GGML_TYPE_F16 || t.type == GGML_TYPE_BF16) {
      continue;
    }
    first.emplace(Key(t.type, t.ne[0]), t);
    if (t.ne[2] > 1) {
      first_3d.emplace(Key(t.type, t.ne[0]), t);
    }
  }

  ggml_backend_t backend = ggml_backend_cuda_init(0);
  if (backend == nullptr) {
    fail("no CUDA backend");
  }

  for (const auto& [key, t] : first) {
    const ggml_type type = key.first;
    const std::string type_name = ggml_ref::upper_name(type);
    const int64_t cols = t.ne[0];
    const std::string file_stem = type_name + ".c" + std::to_string(cols);
    std::ostringstream manifest;
    manifest << "{\n \"type\": \"" << type_name << "\",\n \"stem\": \"" << file_stem
             << "\",\n \"tensor\": \"" << t.name << "\",\n \"cols\": " << cols
             << ",\n \"rows\": " << kRows;

    const std::vector<uint8_t> weights =
        read_bytes(gguf_path, t.file_offset, static_cast<std::size_t>(kRows) * t.row_bytes);
    std::vector<int64_t> plain_cols;
    for (int n = 1; n <= plain_max_cols(type, cols); ++n) {
      const std::vector<float> x = activations(n, cols, 1000u + static_cast<uint32_t>(n));
      const std::vector<float> out = plain_product(backend, t, weights, x, n);
      const std::string stem = file_stem + ".plain.n" + std::to_string(n);
      write_npy_f32(out_dir / (stem + ".x.npy"), {n, cols}, x);
      write_npy_f32(out_dir / (stem + ".out.npy"), {n, kRows}, out);
      plain_cols.push_back(n);
    }
    manifest << ",\n \"plain_cols\": " << json_list(plain_cols);

    const std::vector<uint8_t> glu_weights =
        read_bytes(gguf_path, t.file_offset, static_cast<std::size_t>(2 * kRows) * t.row_bytes);
    for (int n = 1; n <= plain_max_cols(type, cols); ++n) {
      const std::vector<float> x = activations(n, cols, 1500u + static_cast<uint32_t>(n));
      const std::vector<float> out = plain_glu(backend, t, glu_weights, x, n);
      const std::string stem = file_stem + ".glu.n" + std::to_string(n);
      write_npy_f32(out_dir / (stem + ".x.npy"), {n, cols}, x);
      write_npy_f32(out_dir / (stem + ".out.npy"), {n, kRows}, out);
    }

    const auto expert_tensor = first_3d.find(key);
    if (expert_tensor != first_3d.end()) {
      const Tensor& e = expert_tensor->second;
      const int64_t experts[kExperts] = {0, 1, e.ne[2] - 2, e.ne[2] - 1};
      std::vector<uint8_t> expert_weights;
      std::vector<uint8_t> up_weights; // the next kExpertRows rows of each expert
      for (int64_t expert : experts) {
        const std::size_t offset =
            e.file_offset + static_cast<std::size_t>(expert * e.ne[1]) * e.row_bytes;
        const std::size_t bytes = static_cast<std::size_t>(kExpertRows) * e.row_bytes;
        const std::vector<uint8_t> rows = read_bytes(gguf_path, offset, 2 * bytes);
        expert_weights.insert(expert_weights.end(), rows.begin(), rows.begin() + bytes);
        up_weights.insert(up_weights.end(), rows.begin() + bytes, rows.end());
      }
      manifest << ",\n \"experts\": {\n  \"tensor\": \"" << e.name << "\",\n  \"cols\": " << e.ne[0]
               << ",\n  \"rows\": " << kExpertRows << ",\n  \"rows_per_expert\": " << e.ne[1]
               << ",\n  \"experts\": "
               << json_list(std::vector<int64_t>(experts, experts + kExperts))
               << ",\n  \"slots\": " << kSlots << ",\n  \"cases\": [";
      bool first_case = true;
      for (int64_t n_in : {int64_t{1}, kSlots}) {
        for (int tokens = 1; tokens <= experts_max_tokens(type); ++tokens) {
          // Distinct experts per token, counting up from the token index on even tokens and
          // down on odd ones, so the sets and their order change from token to token.
          std::vector<int32_t> ids(static_cast<std::size_t>(tokens * kSlots));
          for (int64_t tok = 0; tok < tokens; ++tok) {
            for (int64_t s = 0; s < kSlots; ++s) {
              const int64_t step = tok % 2 == 0 ? s : kExperts - s;
              ids[static_cast<std::size_t>(tok * kSlots + s)] =
                  static_cast<int32_t>((tok + step) % kExperts);
            }
          }
          const std::vector<float> x = activations(
              tokens * n_in, e.ne[0], 2000u + static_cast<uint32_t>(10 * n_in + tokens));
          const std::vector<float> out =
              experts_product(backend, e, expert_weights, x, ids, n_in, tokens);
          const std::string stem =
              file_stem + ".experts.in" + std::to_string(n_in) + ".t" + std::to_string(tokens);
          write_npy_f32(out_dir / (stem + ".x.npy"), {tokens, n_in, e.ne[0]}, x);
          write_npy_f32(out_dir / (stem + ".out.npy"), {tokens, kSlots, kExpertRows}, out);
          const std::vector<float> glu =
              experts_glu(backend, e, expert_weights, up_weights, x, ids, n_in, tokens);
          const std::string glu_stem =
              file_stem + ".experts_glu.in" + std::to_string(n_in) + ".t" + std::to_string(tokens);
          write_npy_f32(out_dir / (glu_stem + ".x.npy"), {tokens, n_in, e.ne[0]}, x);
          write_npy_f32(out_dir / (glu_stem + ".out.npy"), {tokens, kSlots, kExpertRows}, glu);
          manifest << (first_case ? "\n" : ",\n") << "   {\"in\": " << n_in
                   << ", \"tokens\": " << tokens
                   << ", \"ids\": " << json_list(std::vector<int64_t>(ids.begin(), ids.end()))
                   << "}";
          first_case = false;
        }
      }
      manifest << "\n  ]\n }";
    }
    manifest << "\n}\n";
    std::ofstream(out_dir / (file_stem + ".json")) << manifest.str();
    std::printf("%s: %s, %zu plain cases%s\n", file_stem.c_str(), t.name.c_str(), plain_cols.size(),
                expert_tensor != first_3d.end() ? ", experts" : "");
  }

  ggml_backend_free(backend);
  ggml_ref::close_checkpoint(checkpoint);
  return 0;
}
