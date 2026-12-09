// Reference for ggml_matmul and ggml_matmul_experts: llama.cpp's own CUDA matrix kernels (few-row
// MMQ and MMQ, with the gate and up products fused where llama.cpp fuses them) run on real rows of
// the GGUF checkpoint, through the public ggml API of the llama.cpp build named in host.env.
//
// For every block type with a matrix kernel and every row length in the checkpoint, takes the
// first tensor of that type and row length by name and multiplies its first rows with random
// float activations through ggml_mul_mat, for column counts above those llama.cpp gives to MMVQ on
// this GPU: in the few-row range, just past it, and well past it. kRows rows fill whole tiles of
// MMQ; kOddRows do not, which runs its out-of-bounds variant. The same products run as the first
// half of a SwiGLU feed-forward through ggml_swiglu_split, gate the first kRows rows and up the
// next ones. llama.cpp fuses the two products and the SwiGLU into one MMQ for some block types
// when the output tiles fill the device; for those types one more case of each SwiGLU form is
// sized so that they do. For every type and
// row length that also has 3D expert tensors, cuts kExperts experts of kExpertRows rows out of the
// first of them and multiplies them through ggml_mul_mat_id with kSlots experts per token, with
// the activations shared by the slots and with one row per slot, plainly and as a SwiGLU.
//
// The column and token counts follow llama.cpp's dispatch for an RTX 3090 (compute capability
// 8.6): below them it runs MMVQ, which mmvq_llamacpp.cpp covers. The program refuses to run on
// another device.
//
// Writes into <out_dir>, per type and row length, under the stem <TYPE>.c<cols>:
//   <stem>.json                              tensor names, rows, experts and the cases below
//   <stem>.plain.r<R>.n<N>.{x,out}.npy       float32 [N, cols] and [N, R]
//   <stem>.glu.r<R>.n<N>.{x,out}.npy         float32 [N, cols] and [N, R], R gate rows
//   <stem>.experts.in<I>.t<T>.{x,out}.npy    float32 [T, I, cols] and [T, kSlots, kExpertRows]
//   <stem>.experts_glu.in<I>.t<T>.out.npy    the SwiGLU form, on the activations above
// The expert ids of each case are in the manifest.
//
// usage: mmq_llamacpp <first .gguf file> <out_dir>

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
  std::fprintf(stderr, "mmq_llamacpp: %s\n", what.c_str());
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

constexpr int64_t kRows = 256;         // two tiles of 128 rows
constexpr int64_t kOddRows = 132;      // a partial tile
constexpr int64_t kExpertRows = 128;   // one tile per expert
constexpr int64_t kExperts = 8;        // experts cut out of the expert tensor
constexpr int64_t kSlots = 4;          // experts used per token
constexpr int kMmvqMaxCols = 8;        // MMVQ_MAX_BATCH_SIZE
constexpr int64_t kSms = 82;           // multiprocessors of an RTX 3090
constexpr int64_t kFusedTileRows = 64; // output rows of one tile of the fused MMQ (I / 2)
constexpr int64_t kTileCols = 128;     // columns of one MMQ tile at the largest tile width

// Column counts of the plain products and token counts of the expert products: the end of the
// few-row range (24 columns, 3 groups of 8), just past it, and enough for MMQ's stream-k.
const std::vector<int64_t> kCounts = {24, 25, 130};
// Column counts of the SwiGLU form of the plain products, up to a prompt step.
const std::vector<int64_t> kGluCounts = {25, 130, 512};

// Columns of a plain product that llama.cpp gives to MMVQ on compute capability 8.6, as in
// mmvq_llamacpp.cpp.
int64_t plain_max_cols(ggml_type type, int64_t cols) {
  if (cols < 8 * 256) {
    return kMmvqMaxCols;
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
    return kMmvqMaxCols;
  }
}

// Tokens of an expert product that llama.cpp gives to MMVQ on Turing and later before Ada, as in
// mmvq_llamacpp.cpp.
int64_t experts_max_tokens(ggml_type type) {
  switch (type) {
  case GGML_TYPE_IQ2_S:
  case GGML_TYPE_IQ3_XXS:
    return 7;
  case GGML_TYPE_IQ3_S:
    return 6;
  default:
    return kMmvqMaxCols;
  }
}

// The block types llama.cpp has a matrix kernel for, of those in the checkpoint.
bool has_matrix_kernel(ggml_type type) {
  switch (type) {
  case GGML_TYPE_Q8_0:
  case GGML_TYPE_Q4_K:
  case GGML_TYPE_Q5_K:
  case GGML_TYPE_Q6_K:
  case GGML_TYPE_IQ2_XXS:
  case GGML_TYPE_IQ2_XS:
  case GGML_TYPE_IQ2_S:
  case GGML_TYPE_IQ3_XXS:
  case GGML_TYPE_IQ3_S:
  case GGML_TYPE_IQ4_XS:
    return true;
  default:
    return false;
  }
}

// The block types whose SwiGLU llama.cpp fuses into MMQ (ggml_cuda_mul_mat_q_fusion_matches).
bool has_fused_glu(ggml_type type) {
  switch (type) {
  case GGML_TYPE_Q4_K:
  case GGML_TYPE_Q5_K:
  case GGML_TYPE_Q6_K:
  case GGML_TYPE_Q8_0:
  case GGML_TYPE_IQ4_XS:
    return true;
  default:
    return false;
  }
}

// Columns that give `row_tiles` tiles of output rows per channel enough tiles of columns to fill
// one wave of the device, as ggml_cuda_mmq_fusion_is_efficient asks (90 percent or more).
int64_t filling_cols(int64_t row_tiles) {
  const int64_t col_tiles = std::max<int64_t>(1, kSms / row_tiles);
  return col_tiles * kTileCols - kTileCols / 16;
}

// The counts of `counts` above `max`, and max + 1 when it is below them all.
std::vector<int64_t> counts_above(int64_t max, const std::vector<int64_t>& counts) {
  std::vector<int64_t> above;
  if (max + 1 < counts.front()) {
    above.push_back(max + 1);
  }
  for (int64_t n : counts) {
    if (n > max) {
      above.push_back(n);
    }
  }
  return above;
}

std::vector<float> plain_product(ggml_backend_t backend, const Tensor& t, int64_t rows,
                                 const std::vector<uint8_t>& weights, const std::vector<float>& x,
                                 int64_t ncols) {
  ggml_context* ctx = new_context();
  ggml_tensor* w = ggml_new_tensor_2d(ctx, t.type, t.ne[0], rows);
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
std::vector<float> plain_glu(ggml_backend_t backend, const Tensor& t, int64_t rows,
                             const std::vector<uint8_t>& weights, const std::vector<float>& x,
                             int64_t ncols) {
  ggml_context* ctx = new_context();
  ggml_tensor* gate_w = ggml_new_tensor_2d(ctx, t.type, t.ne[0], rows);
  ggml_tensor* up_w = ggml_new_tensor_2d(ctx, t.type, t.ne[0], rows);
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

// The expert product, or with `up_weights` its SwiGLU form.
std::vector<float> experts_product(ggml_backend_t backend, const Tensor& t,
                                   const std::vector<uint8_t>& weights,
                                   const std::vector<uint8_t>* up_weights,
                                   const std::vector<float>& x, const std::vector<int32_t>& ids,
                                   int64_t n_in, int64_t tokens) {
  ggml_context* ctx = new_context();
  ggml_tensor* w = ggml_new_tensor_3d(ctx, t.type, t.ne[0], kExpertRows, kExperts);
  ggml_tensor* up_w =
      up_weights ? ggml_new_tensor_3d(ctx, t.type, t.ne[0], kExpertRows, kExperts) : nullptr;
  ggml_tensor* in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, t.ne[0], n_in, tokens);
  ggml_tensor* id = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kSlots, tokens);
  ggml_tensor* out = ggml_mul_mat_id(ctx, w, in, id);
  if (up_weights) {
    out = ggml_swiglu_split(ctx, out, ggml_mul_mat_id(ctx, up_w, in, id));
  }
  ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
  ggml_backend_tensor_set(w, weights.data(), 0, weights.size());
  if (up_weights) {
    ggml_backend_tensor_set(up_w, up_weights->data(), 0, up_weights->size());
  }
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
    std::fprintf(stderr, "usage: mmq_llamacpp <first .gguf file> <out_dir>\n");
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
    if (!has_matrix_kernel(t.type)) {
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
    const int64_t cols = t.ne[0];
    const std::string file_stem = ggml_ref::upper_name(type) + ".c" + std::to_string(cols);
    std::ostringstream manifest;
    manifest << "{\n \"type\": \"" << ggml_ref::upper_name(type) << "\",\n \"stem\": \""
             << file_stem << "\",\n \"tensor\": \"" << t.name << "\",\n \"cols\": " << cols;

    // Plain products of whole and partial tiles of rows.
    const std::vector<int64_t> counts = counts_above(plain_max_cols(type, cols), kCounts);
    manifest << ",\n \"plain\": [";
    bool first_case = true;
    std::vector<int64_t> row_counts = {std::min(kRows, t.ne[1])};
    if (t.ne[1] > kOddRows) {
      row_counts.push_back(kOddRows);
    }
    for (int64_t rows : row_counts) {
      const std::vector<uint8_t> weights =
          read_bytes(gguf_path, t.file_offset, static_cast<std::size_t>(rows) * t.row_bytes);
      for (int64_t n : counts) {
        const std::vector<float> x = activations(n, cols, 3000u + static_cast<uint32_t>(n + rows));
        const std::vector<float> out = plain_product(backend, t, rows, weights, x, n);
        const std::string stem =
            file_stem + ".plain.r" + std::to_string(rows) + ".n" + std::to_string(n);
        write_npy_f32(out_dir / (stem + ".x.npy"), {n, cols}, x);
        write_npy_f32(out_dir / (stem + ".out.npy"), {n, rows}, out);
        manifest << (first_case ? "\n" : ",\n") << "  {\"rows\": " << rows << ", \"n\": " << n
                 << "}";
        first_case = false;
      }
    }
    manifest << "\n ]";

    // The SwiGLU form: gate the first R rows, up the next R. Where llama.cpp fuses it, one more
    // case of up to 40 tiles of rows, with columns that fill the device.
    std::vector<std::pair<int64_t, int64_t>> glu_cases; // rows, columns
    for (int64_t n : counts_above(plain_max_cols(type, cols), kGluCounts)) {
      glu_cases.emplace_back(std::min(kRows, t.ne[1] / 2), n);
    }
    if (has_fused_glu(type)) {
      const int64_t rows = std::min<int64_t>(
          40 * kFusedTileRows, t.ne[1] / 2 / (2 * kFusedTileRows) * (2 * kFusedTileRows));
      if (rows > 0) {
        glu_cases.emplace_back(rows, filling_cols(rows / kFusedTileRows));
      }
    }
    manifest << ",\n \"glu\": [";
    first_case = true;
    for (const auto& [rows, n] : glu_cases) {
      const std::vector<uint8_t> weights =
          read_bytes(gguf_path, t.file_offset, static_cast<std::size_t>(2 * rows) * t.row_bytes);
      const std::vector<float> x = activations(n, cols, 3500u + static_cast<uint32_t>(n + rows));
      const std::vector<float> out = plain_glu(backend, t, rows, weights, x, n);
      const std::string stem =
          file_stem + ".glu.r" + std::to_string(rows) + ".n" + std::to_string(n);
      write_npy_f32(out_dir / (stem + ".x.npy"), {n, cols}, x);
      write_npy_f32(out_dir / (stem + ".out.npy"), {n, rows}, out);
      manifest << (first_case ? "\n" : ",\n") << "  {\"rows\": " << rows << ", \"n\": " << n << "}";
      first_case = false;
    }
    manifest << "\n ]";

    const auto expert_tensor = first_3d.find(key);
    if (expert_tensor != first_3d.end()) {
      const Tensor& e = expert_tensor->second;
      std::vector<int64_t> experts;
      for (int64_t i = 0; i < kExperts / 2; ++i) {
        experts.push_back(i);
      }
      for (int64_t i = kExperts / 2; i > 0; --i) {
        experts.push_back(e.ne[2] - i);
      }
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
               << ",\n  \"experts\": " << json_list(experts) << ",\n  \"slots\": " << kSlots
               << ",\n  \"cases\": [";
      first_case = true;
      for (int64_t n_in : {int64_t{1}, kSlots}) {
        std::vector<int64_t> token_counts = counts_above(experts_max_tokens(type), kCounts);
        if (has_fused_glu(type)) {
          token_counts.push_back(filling_cols(kExperts * kExpertRows / kFusedTileRows));
        }
        for (int64_t tokens : token_counts) {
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
              tokens * n_in, e.ne[0], 4000u + static_cast<uint32_t>(1000 * n_in + tokens));
          const std::string suffix = ".in" + std::to_string(n_in) + ".t" + std::to_string(tokens);
          const std::vector<float> out =
              experts_product(backend, e, expert_weights, nullptr, x, ids, n_in, tokens);
          write_npy_f32(out_dir / (file_stem + ".experts" + suffix + ".x.npy"),
                        {tokens, n_in, e.ne[0]}, x);
          write_npy_f32(out_dir / (file_stem + ".experts" + suffix + ".out.npy"),
                        {tokens, kSlots, kExpertRows}, out);
          const std::vector<float> glu =
              experts_product(backend, e, expert_weights, &up_weights, x, ids, n_in, tokens);
          write_npy_f32(out_dir / (file_stem + ".experts_glu" + suffix + ".out.npy"),
                        {tokens, kSlots, kExpertRows}, glu);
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
    std::printf("%s: %s%s\n", file_stem.c_str(), t.name.c_str(),
                expert_tensor != first_3d.end() ? ", experts" : "");
  }

  ggml_backend_free(backend);
  ggml_ref::close_checkpoint(checkpoint);
  return 0;
}
