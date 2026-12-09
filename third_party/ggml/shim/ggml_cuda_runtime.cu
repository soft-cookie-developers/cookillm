// The runtime functions that the vendored ggml-cuda sources call and that llama.cpp defines in
// ggml.c and ggml-cuda.cu, which cookiLLM does not build. Each does what llama.cpp's does for
// the one device and the uses cookiLLM has (see README.md here):
//
// - ggml_abort and ggml_cuda_error print the message and abort, as llama.cpp's do without an abort
//   callback. cookiLLM checks every argument before calling into ggml, so either means a bug.
// - ggml_cuda_set_device is llama.cpp's for physical devices, which are the only ones here.
// - ggml_cuda_info describes the visible CUDA devices with the fields MMQ and the id helper read,
//   computed as ggml_cuda_init does (compute capability as 100 * major + 10 * minor).
// - ggml_cuda_kernel_can_use_pdl is llama.cpp's test: a kernel takes programmatic dependent launch
//   only if it was compiled to PTX 9.0 or newer, so never for cookiLLM's sm_86 build.
// - ggml_backend_cuda_context is built only to lend MMQ a memory pool: cookiLLM installs its own
//   pool over a caller's workspace before each use, so new_pool_for_device is never reached.
// - get_mmvq_mmid_max_batch is mmvq.cu's, whose matrix-vector kernels cookiLLM ports itself
//   (src/kernels/cuda/ggml_matvec.cu) rather than building: the few-row MMQ asks it where MMVQ
//   stops for expert products. Only its NVIDIA branch is kept, with the two tables it reads.
// - ggml_cuda_stream_context is defined in llama.cpp's graph.cuh, which is not vendored; the
//   context holds one only through a pointer cookiLLM never sets, so an empty definition serves.

#include "common.cuh"
#include "mmvq.cuh"

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>

struct ggml_cuda_stream_context {};

void ggml_abort(const char* file, int line, const char* fmt, ...) {
  std::fflush(stdout);
  std::fprintf(stderr, "%s:%d: ", file, line);
  va_list args;
  va_start(args, fmt);
  std::vfprintf(stderr, fmt, args);
  va_end(args);
  std::fprintf(stderr, "\n");
  std::abort();
}

void ggml_cuda_error(const char* stmt, const char* func, const char* file, int line,
                     const char* msg) {
  int id = -1;
  (void)cudaGetDevice(&id);
  std::fprintf(stderr, GGML_CUDA_NAME " error: %s\n", msg);
  std::fprintf(stderr, "  current device: %d, in function %s at %s:%d\n", id, func, file, line);
  std::fprintf(stderr, "  %s\n", stmt);
  GGML_ABORT(GGML_CUDA_NAME " error");
}

int ggml_cuda_get_device() {
  int id = 0;
  CUDA_CHECK(cudaGetDevice(&id));
  return id;
}

void ggml_cuda_set_device(int device) {
  int current_device;
  CUDA_CHECK(cudaGetDevice(&current_device));
  if (device == current_device) {
    return;
  }
  CUDA_CHECK(cudaSetDevice(device));
}

namespace {

ggml_cuda_device_info make_info() {
  ggml_cuda_device_info info = {};
  if (cudaGetDeviceCount(&info.physical_device_count) != cudaSuccess) {
    return info;
  }
  GGML_ASSERT(info.physical_device_count <= GGML_CUDA_MAX_DEVICES);
  info.device_count = info.physical_device_count;
  for (int id = 0; id < info.device_count; ++id) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
    ggml_cuda_device_info::cuda_device_info& device = info.devices[id];
    device.physical_device = id;
    device.physical_share_count = 1;
    device.virtual_index = 0;
    device.integrated = false;
    device.type = prop.integrated ? GGML_BACKEND_DEVICE_TYPE_IGPU : GGML_BACKEND_DEVICE_TYPE_GPU;
    device.nsm = prop.multiProcessorCount;
    device.smpb = prop.sharedMemPerBlock;
    device.smpbo = prop.sharedMemPerBlockOptin;
    device.warp_size = prop.warpSize;
    device.total_vram = prop.totalGlobalMem;
    device.cc = 100 * prop.major + 10 * prop.minor;
  }
  return info;
}

} // namespace

const ggml_cuda_device_info& ggml_cuda_info() {
  static const ggml_cuda_device_info info = make_info();
  return info;
}

bool ggml_cuda_kernel_can_use_pdl(const void* kernel) {
  static std::mutex mutex;
  static std::unordered_map<const void*, bool> cache;
  const std::lock_guard<std::mutex> lock(mutex);
  const auto it = cache.find(kernel);
  if (it != cache.end()) {
    return it->second;
  }
  cudaFuncAttributes attr = {};
  CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));
  const bool can_use_pdl = attr.ptxVersion >= 90;
  cache.emplace(kernel, can_use_pdl);
  return can_use_pdl;
}

ggml_backend_cuda_context::ggml_backend_cuda_context(int device)
    : device(device), name(GGML_CUDA_NAME + std::to_string(device)) {}

ggml_backend_cuda_context::~ggml_backend_cuda_context() = default;

std::unique_ptr<ggml_cuda_pool>
ggml_backend_cuda_context::new_pool_for_device(ggml_backend_cuda_context&, int, int) {
  GGML_ABORT("cookiLLM gives MMQ its pool before use");
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
  switch (type) {
  case GGML_TYPE_IQ1_S:
    return 6;
  case GGML_TYPE_IQ1_M:
    return 6;
  case GGML_TYPE_IQ2_S:
    return 4;
  case GGML_TYPE_IQ2_XS:
    return 5;
  case GGML_TYPE_IQ2_XXS:
    return 5;
  case GGML_TYPE_IQ3_S:
    return 4;
  case GGML_TYPE_IQ3_XXS:
    return 4;
  case GGML_TYPE_IQ4_NL:
    return 6;
  case GGML_TYPE_IQ4_XS:
    return 5;
  case GGML_TYPE_MXFP4:
    return 4;
  case GGML_TYPE_NVFP4:
    return 4;
  case GGML_TYPE_Q2_K:
    return 4;
  case GGML_TYPE_Q3_K:
    return 4;
  case GGML_TYPE_Q4_0:
    return 6;
  case GGML_TYPE_Q4_1:
    return 6;
  case GGML_TYPE_Q4_K:
    return 5;
  case GGML_TYPE_Q5_0:
    return 6;
  case GGML_TYPE_Q5_1:
    return 6;
  case GGML_TYPE_Q5_K:
    return 5;
  case GGML_TYPE_Q6_K:
    return 4;
  case GGML_TYPE_Q8_0:
    return 4;
  default:
    return MMVQ_MAX_BATCH_SIZE;
  }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
  switch (type) {
  case GGML_TYPE_IQ2_S:
    return 7;
  case GGML_TYPE_IQ3_S:
    return 6;
  case GGML_TYPE_IQ3_XXS:
    return 7;
  case GGML_TYPE_MXFP4:
    return 7;
  case GGML_TYPE_NVFP4:
    return 8;
  case GGML_TYPE_Q2_K:
    return 7;
  case GGML_TYPE_Q3_K:
    return 5;
  default:
    return MMVQ_MAX_BATCH_SIZE;
  }
}

int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
  // NVIDIA: P100, Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
  GGML_ASSERT(GGML_CUDA_CC_IS_NVIDIA(cc));
  cc = ggml_cuda_highest_compiled_arch(cc);
  if (cc == GGML_CUDA_CC_PASCAL || cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
    return MMVQ_MAX_BATCH_SIZE;
  }
  if (cc >= GGML_CUDA_CC_TURING) {
    return get_mmvq_mmid_max_batch_turing_plus(type);
  }
  return get_mmvq_mmid_max_batch_pascal_older(type);
}
