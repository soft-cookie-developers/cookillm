#pragma once

// A 4-bit key/value cache, as llama.cpp keeps one with -ctk q4_0 -ctv q4_0. Each head of a
// position is q4_0 blocks (kernels/q4_0.hpp):
//
//   cache  U8 [slots, capacity, kv_heads, q4_0_bytes(head_dim)], one for keys and one for values
//
// Before rounding to 4 bits, llama.cpp turns each key head by the Walsh-Hadamard transform in
// blocks of key_rotation_block(head_dim) values, and each value head in blocks of
// kValueRotationBlock, which spreads a head's large values over the block before it shares one
// scale. Queries take the keys' turn too, so their dot products with the keys are unchanged, and
// attention's output takes the values' turn back (the transform is its own inverse):
//
//   rotate_heads_f32(q, key_rotation_block(head_dim))      before attention
//   rotate_heads_f32(out, kValueRotationBlock)              after it
//
// head_dim is a multiple of 64 and at most kMaxAttentionHeadDim.

#include "core/backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm {

inline constexpr std::int64_t kValueRotationBlock = 64;

// The block of a key head's rotation: from 64, doubled while it still divides head_dim, as
// llama_kv_cache picks n_rot_k.
std::int64_t key_rotation_block(std::int64_t head_dim);

// Writes the new keys and values, turned and rounded to q4_0: cache[slots[t], positions[t]] =
// k[t] and v[t].
//
//   k, v       F32 [n, kv_heads, head_dim]; only the values of a head need be adjacent, so each
//              may be some heads of a wider projection
//   slots      I32 [n], positions I32 [n]
Status write_kv_q4_0(Backend& backend, const TensorView& k_cache, const TensorView& v_cache,
                     const TensorView& k, const TensorView& v, const TensorView& slots,
                     const TensorView& positions);

// Turns each head of x (F32 [n, heads, head_dim], contiguous) in place by the Walsh-Hadamard
// transform in blocks of `block` values: a power of two from 32 to head_dim.
Status rotate_heads_f32(Backend& backend, const TensorView& x, std::int64_t block);

// attention_decode_f16kv (kernels/attention_f16kv.hpp) over q4_0 caches, with the same arguments
// and workspace: q is turned as the keys are, and out comes out turned as the values are.
Status attention_decode_q4kv(Backend& backend, const TensorView& out, const TensorView& q,
                             const TensorView& k_cache, const TensorView& v_cache,
                             const TensorView& slots, const TensorView& positions, float scale,
                             const TensorView& workspace, const TensorView& selected = TensorView(),
                             const TensorView& counts = TensorView());

} // namespace cookillm
