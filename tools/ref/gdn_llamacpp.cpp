// Reference for gated_delta_chunked_f32: llama.cpp's own gated delta rule over a run of one
// sequence's tokens, run on the GPU through the public ggml API of the llama.cpp build named in
// host.env.
//
// Builds the part of qwen4exp's build_layer_attn_linear between the convolution and the gated
// norm, with the same ops on the same views: q and k through build_gdn_l2_norm (rms_norm with
// eps / dk, then a scale by 1 / sqrt(dk)), beta through sigmoid, the gate as
// softplus(alpha + ssm_dt) * ssm_a, then ggml_gated_delta_net_ext. The convolved rows, the beta
// and alpha rows and the starting state are random; ssm_dt and ssm_a are the first recurrent
// layer's, and eps is the checkpoint's. From 64 tokens on, llama.cpp runs its chunked tensor-core
// kernel for this shape on compute capability 8.6.
//
// Writes into <out_dir>, per token count N, under the stem gdn.n<N>:
//   gdn.json                         layer tensors, heads, head size, eps and token counts
//   <stem>.{conv,ba,state}.npy       float32 [N, channels], [N, 2 * value_heads] and
//                                    [value_heads, dim, dim] (value index, then key index)
//   <stem>.{out,state_out}.npy       float32 [N, value_heads, dim] and the state after the run
//
// usage: gdn_llamacpp <first .gguf file> <out_dir>

#include "ggml-cuda.h"
#include "ggml_ref.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

[[noreturn]] void ggml_ref::fail(const std::string& what) {
  std::fprintf(stderr, "gdn_llamacpp: %s\n", what.c_str());
  std::exit(1);
}

namespace {

using ggml_ref::fail;
using ggml_ref::json_list;
using ggml_ref::read_bytes;
using ggml_ref::Tensor;
using ggml_ref::write_npy_f32;

// The chunked kernel's smallest run, a run that ends inside a chunk of 16, and a prompt step.
const std::vector<int64_t> kCounts = {64, 100, 1024};

struct Shape {
  int64_t key_heads = 0;
  int64_t value_heads = 0;
  int64_t dim = 0;
  int64_t channels() const { return 2 * key_heads * dim + value_heads * dim; }
};

std::vector<float> normal(std::size_t count, float sigma, uint32_t seed) {
  std::mt19937 gen(seed);
  std::normal_distribution<float> dist(0.0f, sigma);
  std::vector<float> values(count);
  for (float& v : values) {
    v = dist(gen);
  }
  return values;
}

Tensor find(const ggml_ref::Checkpoint& c, const std::string& name) {
  for (const Tensor& t : c.tensors) {
    if (t.name == name) {
      return t;
    }
  }
  fail("no tensor " + name);
}

std::vector<float> read_f32(const std::string& gguf_path, const Tensor& t) {
  if (t.type != GGML_TYPE_F32) {
    fail(t.name + " is not F32");
  }
  const std::vector<uint8_t> bytes = read_bytes(gguf_path, t.file_offset, t.row_bytes * t.ne[1]);
  std::vector<float> values(bytes.size() / sizeof(float));
  std::memcpy(values.data(), bytes.data(), bytes.size());
  return values;
}

float rms_eps(const ggml_ref::Checkpoint& c) {
  const std::string suffix = ".attention.layer_norm_rms_epsilon";
  for (int64_t i = 0; i < gguf_get_n_kv(c.gguf); ++i) {
    const std::string key = gguf_get_key(c.gguf, i);
    if (key.size() > suffix.size() &&
        key.compare(key.size() - suffix.size(), suffix.size(), suffix) == 0) {
      return gguf_get_val_f32(c.gguf, i);
    }
  }
  fail("no rms epsilon in the checkpoint");
}

struct Run {
  std::vector<float> out;
  std::vector<float> state_out;
};

Run run(ggml_backend_t backend, const Shape& s, int64_t n, float eps,
        const std::vector<float>& conv_values, const std::vector<float>& ba_values,
        const std::vector<float>& dt_values, const std::vector<float>& a_values,
        const std::vector<float>& state_values) {
  ggml_init_params params{ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true};
  ggml_context* ctx = ggml_init(params);
  const int64_t d = s.dim;
  const int64_t hk = s.key_heads;
  const int64_t h = s.value_heads;
  ggml_tensor* conv = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s.channels(), n, 1);
  ggml_tensor* ba = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2 * h, n, 1);
  ggml_tensor* dt = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, h);
  ggml_tensor* a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, h);
  ggml_tensor* state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, d, h, 1);

  // build_layer_attn_linear's views of the convolved rows and of the beta and alpha rows.
  const size_t row = conv->nb[1];
  const size_t value = ggml_element_size(conv);
  ggml_tensor* q = ggml_view_4d(ctx, conv, d, hk, n, 1, d * value, row, row * n, 0);
  ggml_tensor* k = ggml_view_4d(ctx, conv, d, hk, n, 1, d * value, row, row * n, hk * d * value);
  ggml_tensor* v = ggml_view_4d(ctx, conv, d, h, n, 1, d * value, row, row * n, 2 * hk * d * value);
  ggml_tensor* beta = ggml_view_4d(ctx, ba, 1, h, n, 1, value, ba->nb[1], ba->nb[1] * n, 0);
  ggml_tensor* alpha = ggml_view_3d(ctx, ba, h, n, 1, ba->nb[1], ba->nb[1] * n, h * value);

  beta = ggml_sigmoid(ctx, beta);
  ggml_tensor* gate = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, dt)), a);
  gate = ggml_reshape_4d(ctx, gate, 1, h, n, 1);
  // build_gdn_l2_norm
  const float dims = static_cast<float>(d);
  q = ggml_scale(ctx, ggml_rms_norm(ctx, q, eps / dims), 1.0f / sqrtf(dims));
  k = ggml_scale(ctx, ggml_rms_norm(ctx, k, eps / dims), 1.0f / sqrtf(dims));

  ggml_tensor* result = ggml_gated_delta_net_ext(ctx, q, k, v, gate, beta, state, nullptr, nullptr,
                                                 nullptr, nullptr, false);

  ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
  ggml_backend_tensor_set(conv, conv_values.data(), 0, conv_values.size() * sizeof(float));
  ggml_backend_tensor_set(ba, ba_values.data(), 0, ba_values.size() * sizeof(float));
  ggml_backend_tensor_set(dt, dt_values.data(), 0, dt_values.size() * sizeof(float));
  ggml_backend_tensor_set(a, a_values.data(), 0, a_values.size() * sizeof(float));
  ggml_backend_tensor_set(state, state_values.data(), 0, state_values.size() * sizeof(float));
  const std::vector<float> values = ggml_ref::compute(backend, ctx, result);
  ggml_backend_buffer_free(buffer);
  ggml_free(ctx);

  // The output rows, then the state after the run (build_delta_net's views).
  const auto out_count = static_cast<std::size_t>(d * h * n);
  const auto state_count = static_cast<std::size_t>(d * d * h);
  if (values.size() < out_count + state_count) {
    fail("the result holds " + std::to_string(values.size()) + " values");
  }
  Run r;
  r.out.assign(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(out_count));
  r.state_out.assign(values.begin() + static_cast<std::ptrdiff_t>(out_count),
                     values.begin() + static_cast<std::ptrdiff_t>(out_count + state_count));
  return r;
}

} // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: gdn_llamacpp <first .gguf file> <out_dir>\n");
    return 2;
  }
  const std::string gguf_path = argv[1];
  const std::filesystem::path out_dir = argv[2];
  std::filesystem::create_directories(out_dir);

  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || prop.major != 8 || prop.minor != 6) {
    fail("the chunked kernel's path here follows the dispatch for compute capability 8.6");
  }

  ggml_ref::Checkpoint checkpoint = ggml_ref::open_checkpoint(gguf_path);
  // The first recurrent layer: the first with ssm_a.
  std::string layer;
  for (const Tensor& t : checkpoint.tensors) {
    if (t.name.size() > 6 && t.name.compare(t.name.size() - 6, 6, ".ssm_a") == 0) {
      layer = t.name.substr(0, t.name.size() - 6);
      break;
    }
  }
  if (layer.empty()) {
    fail("no recurrent layer in the checkpoint");
  }
  const Tensor a_tensor = find(checkpoint, layer + ".ssm_a");
  const Tensor dt_tensor = find(checkpoint, layer + ".ssm_dt.bias");
  const Tensor conv_tensor = find(checkpoint, layer + ".ssm_conv1d.weight");
  const Tensor norm_tensor = find(checkpoint, layer + ".ssm_norm.weight");
  Shape s;
  s.value_heads = a_tensor.ne[0];
  s.dim = norm_tensor.ne[0];
  s.key_heads = (conv_tensor.ne[1] - s.value_heads * s.dim) / (2 * s.dim);
  const float eps = rms_eps(checkpoint);
  const std::vector<float> a = read_f32(gguf_path, a_tensor);
  const std::vector<float> dt = read_f32(gguf_path, dt_tensor);

  ggml_backend_t backend = ggml_backend_cuda_init(0);
  if (backend == nullptr) {
    fail("no CUDA backend");
  }

  for (int64_t n : kCounts) {
    const auto seed = static_cast<uint32_t>(7000 + n);
    const std::vector<float> conv = normal(static_cast<std::size_t>(n * s.channels()), 1.0f, seed);
    const std::vector<float> ba =
        normal(static_cast<std::size_t>(n * 2 * s.value_heads), 1.0f, seed + 1);
    const std::vector<float> state =
        normal(static_cast<std::size_t>(s.value_heads * s.dim * s.dim), 0.05f, seed + 2);
    const Run r = run(backend, s, n, eps, conv, ba, dt, a, state);
    const std::string stem = "gdn.n" + std::to_string(n);
    write_npy_f32(out_dir / (stem + ".conv.npy"), {n, s.channels()}, conv);
    write_npy_f32(out_dir / (stem + ".ba.npy"), {n, 2 * s.value_heads}, ba);
    write_npy_f32(out_dir / (stem + ".state.npy"), {s.value_heads, s.dim, s.dim}, state);
    write_npy_f32(out_dir / (stem + ".out.npy"), {n, s.value_heads, s.dim}, r.out);
    write_npy_f32(out_dir / (stem + ".state_out.npy"), {s.value_heads, s.dim, s.dim}, r.state_out);
    std::printf("%s\n", stem.c_str());
  }

  std::ostringstream manifest;
  manifest << "{\n \"a\": \"" << a_tensor.name << "\",\n \"dt_bias\": \"" << dt_tensor.name
           << "\",\n \"key_heads\": " << s.key_heads << ",\n \"value_heads\": " << s.value_heads
           << ",\n \"dim\": " << s.dim << ",\n \"eps\": " << eps
           << ",\n \"n\": " << json_list(kCounts) << "\n}\n";
  std::ofstream(out_dir / "gdn.json") << manifest.str();

  ggml_backend_free(backend);
  ggml_ref::close_checkpoint(checkpoint);
  return 0;
}
