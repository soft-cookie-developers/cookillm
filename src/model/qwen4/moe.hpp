#pragma once

// The mixture-of-experts feed-forward block of Qwen4 in decode, as llama.cpp's build_moe_ffn and
// the qwen4exp graph compute it:
//
//   ids, w  = the experts_used largest of softmax(router(x)), weights renormalized
//   routed  = sum over chosen e of w_e * down_e(silu(gate_e(x)) * up_e(x))
//   shared  = sigmoid(shared_router . x) * shared_down(silu(shared_gate(x)) * shared_up(x))
//   out     = routed + shared

#include "core/backend.hpp"
#include "core/device_arena.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"
#include "io/gguf_checkpoint.hpp"
#include "model/qwen4/config.hpp"
#include "model/qwen4/linear.hpp"
#include "model/qwen4/step.hpp"

namespace cookillm::qwen4 {

struct Moe {
  Matrix router; // F32, hidden to experts
  ExpertMatrices gate;
  ExpertMatrices up;
  ExpertMatrices down;
  Matrix shared_router; // F32, hidden to 1
  Matrix shared_gate;
  Matrix shared_up;
  Matrix shared_down;
};

Result<Moe> load_moe(Backend& backend, DeviceArena& arena, const GgufCheckpoint& checkpoint,
                     int layer, const Config& config);

// The most scratch moe_decode holds at once for a step of n rows.
std::size_t moe_scratch_bytes(const Backend& backend, const Moe& layer, std::int64_t n,
                              const Config& config);

// out (F32 [n, hidden]) = the block applied to x (F32 [n, hidden]); `q8` is x's q8_1 form.
Status moe_decode(Backend& backend, DeviceArena& scratch, const TensorView& out,
                  const TensorView& x, const TensorView& q8, const Moe& layer, const Step& step,
                  const Config& config);

} // namespace cookillm::qwen4
