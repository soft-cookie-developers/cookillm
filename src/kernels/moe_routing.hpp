#pragma once

// The routing and the weighted sum around a mixture-of-experts feed-forward block, as llama.cpp's
// build_moe_ffn computes them for softmax gating with normalized weights.

#include "core/backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

namespace cookillm {

// The experts with the largest probabilities, and their weights:
//
//   p        = softmax(logits[t])
//   ids[t]   = the k experts of largest p, largest first; ties go to the lower expert id
//   w[t]     = p[ids[t]] / max(sum of p[ids[t]], 2^-14)
//
//   logits   F32 [n, experts], contiguous
//   ids      I32 [n, k], contiguous
//   weights  F32 [n, k], contiguous
//
// experts is at most kMoeMaxExperts and k at most experts.
inline constexpr std::int64_t kMoeMaxExperts = 1024;
Status moe_route(Backend& backend, const TensorView& ids, const TensorView& weights,
                 const TensorView& logits);

// out[t] = sum over k of weights[t][k] * experts[t][k], added in slot order, then plus
// sigmoid(shared_logit[t]) * shared[t]: the routed experts and the gated shared expert.
//
//   experts       F32 [n, k, dim], contiguous
//   weights       F32 [n, k], contiguous
//   shared        F32 [n, dim], contiguous
//   shared_logit  F32 [n, 1], contiguous
//   out           F32 [n, dim], contiguous
Status moe_combine(Backend& backend, const TensorView& out, const TensorView& experts,
                   const TensorView& weights, const TensorView& shared,
                   const TensorView& shared_logit);

} // namespace cookillm
