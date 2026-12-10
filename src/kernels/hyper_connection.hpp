#pragma once

// The elementwise steps of hyper-connections: the residual is kept as `hc` parallel streams of the
// hidden size, which a mixer collapses into one block input and a combine step widens again.
// The matrix products between these steps (the low-rank down and up projections) run through the
// linear kernels.
//
// One mixer, for streams x [hc, dim] of one token:
//
//   xn      = rms_norm(x[s]) * w_norm[s] per stream                  (rms_norm_f32)
//   p       = down(xn) / hc               [low_rank (+ hc inject values)]
//   lo      = silu(p[:low_rank]),  inject = p[low_rank:]             (hc_low_rank)
//   gate    = up(lo)                      [hc * dim]
//   mixed   = mean over s of xn[s] * sigmoid(gate[s])                (hc_mix)
//
// and after the block: x[s] += block_out * 2 * sigmoid(inject[s])     (hc_combine)

#include "core/backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

namespace cookillm {

// The residual streams start as copies of the embedding: res[t][s] = x[t].
//
//   x    F32 [n, dim], contiguous
//   res  F32 [n, hc, dim], contiguous
Status hc_expand(Backend& backend, const TensorView& res, const TensorView& x);

// Each stream of a token paired with a vector the streams share: out[t][s] = [shared[t] ;
// streams[t][s]], the input the multi-token prediction block projects per stream.
//
//   shared   F32 [n, dim], contiguous
//   streams  F32 [n, hc, dim], contiguous
//   out      F32 [n, hc, 2 * dim], contiguous
Status hc_pair(Backend& backend, const TensorView& out, const TensorView& shared,
               const TensorView& streams);

// lo = silu(proj[:, :low_rank] / hc) and, when `inject` is not empty, inject = proj[:, low_rank:]
// / hc.
//
//   proj    F32 [n, low_rank + inject columns], contiguous
//   lo      F32 [n, low_rank], contiguous
//   inject  F32 [n, hc] contiguous, or an empty view (rank 0) for a mixer without one
//   lo_q8   U8 [n, low_rank / 32 * 36], or an empty view: when given, lo is also written there
//           as quantize_q8_1 writes it
Status hc_low_rank(Backend& backend, const TensorView& lo, const TensorView& inject,
                   const TensorView& proj, int hc, const TensorView& lo_q8 = TensorView());

// out[t] = sum over s of xn[t][s] * sigmoid(gate[t][s]), divided by hc.
//
//   xn, gate  F32 [n, hc, dim], contiguous
//   out       F32 [n, dim], contiguous
//   q8        U8 [n, dim / 32 * 36], or an empty view: when given, out is also written there as
//             quantize_q8_1 writes it
Status hc_mix(Backend& backend, const TensorView& out, const TensorView& xn, const TensorView& gate,
              const TensorView& q8 = TensorView());

// res[t][s] += block[t] * 2 * sigmoid(inject[t][s]).
//
//   res     F32 [n, hc, dim], contiguous
//   block   F32 [n, dim], contiguous
//   inject  F32 [n, hc], contiguous
Status hc_combine(Backend& backend, const TensorView& res, const TensorView& block,
                  const TensorView& inject);

// hc_combine(res, block, inject) and then rms_norm_f32(xn, res, weight, eps, xn_q8) in one pass:
// the residual update after a block and the norm the next mixer starts with. The results equal
// those two calls.
//
//   res, xn  F32 [n, hc, dim], contiguous
//   block    F32 [n, dim], contiguous
//   inject   F32 [n, hc], contiguous
//   weight   F32 [1 or hc, dim]
//   xn_q8    U8 [n, hc * dim / 32 * 36], or an empty view, as rms_norm_f32 takes it
Status hc_combine_norm(Backend& backend, const TensorView& res, const TensorView& block,
                       const TensorView& inject, const TensorView& xn, const TensorView& weight,
                       float eps, const TensorView& xn_q8 = TensorView());

} // namespace cookillm
