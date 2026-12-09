#pragma once

// The tensor-core and asynchronous-copy instructions of compute capability 8.0 that cookiLLM's own
// kernels use, as inline PTX. Fragment layouts are PTX's for mma.m16n8k16 with float16 operands and
// float32 sums: with g = lane / 4 and t = lane % 4,
//
//   A (16 x 16, rows)     a[0] = (g, 2t..2t+1)  a[1] = (g+8, 2t..)  a[2] = (g, 2t+8..)  a[3] =
//   (g+8, 2t+8..) B (16 x 8, columns)   b[0] = (2t..2t+1, g)  b[1] = (2t+8.., g) C (16 x 8) c[0..1]
//   = (g, 2t..2t+1)  c[2..3] = (g+8, 2t..2t+1)

#include <cstdint>

#include <cuda_fp16.h>

namespace cookillm::cuda::sm80 {

__device__ inline std::uint32_t shared_address(const void* pointer) {
  return static_cast<std::uint32_t>(__cvta_generic_to_shared(pointer));
}

// Four 8 x 8 matrices of 16-bit values from shared memory. Lanes 8i to 8i + 7 give the row
// addresses of matrix i; register i of each lane gets matrix i's values (lane / 4, 2 (lane % 4)
// and the next), or with `trans` those of its transpose.
__device__ inline void ldmatrix_x4(std::uint32_t (&r)[4], const void* row) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(shared_address(row)));
}

__device__ inline void ldmatrix_x4_trans(std::uint32_t (&r)[4], const void* row) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(shared_address(row)));
}

// c += a * b, float16 operands and float32 sums.
__device__ inline void mma_16816(float (&c)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                 std::uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 16 bytes from global to shared memory without passing through registers, in the current group.
__device__ inline void cp_async_16(void* shared, const void* global) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(shared_address(shared)),
               "l"(global));
}

// Copies 8 bytes from global to shared memory without waiting, through L1 (cp.async.cg takes
// only 16). Both addresses must be 8-byte aligned.
__device__ inline void cp_async_8(void* shared, const void* global) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(shared_address(shared)),
               "l"(global));
}

__device__ inline void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

// Waits until at most `pending` of this thread's groups are still in flight.
template <int pending> __device__ inline void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(pending));
}

__device__ inline std::uint32_t pack_half2(float low, float high) {
  const __half2 h = __floats2half2_rn(low, high);
  return *reinterpret_cast<const std::uint32_t*>(&h);
}

} // namespace cookillm::cuda::sm80
