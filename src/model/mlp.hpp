#pragma once

// The gated SiLU MLP of a decoder layer: down_proj(silu(gate_proj(x)) * up_proj(x)).

#include "core/backend.hpp"
#include "core/device_arena.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"
#include "io/checkpoint.hpp"
#include "kernels/linear.hpp"

#include <string>

namespace cookillm {

struct Mlp {
  Int4Linear gate;
  Int4Linear up;
  Int4Linear down;
};

// Loads one int4 linear layer (`name` without the .weight_packed suffix) for `backend`: the
// checkpoint tensors go through `staging` and the prepared weights stay in `weights`. Staging is
// given back before returning.
Result<Int4Linear> load_int4_linear(Backend& backend, DeviceArena& weights, DeviceArena& staging,
                                    const ShardedCheckpoint& checkpoint, const std::string& name);

// Loads the MLP under `prefix`, for example "model.language_model.layers.0.mlp".
Result<Mlp> load_mlp(Backend& backend, DeviceArena& weights, DeviceArena& staging,
                     const ShardedCheckpoint& checkpoint, const std::string& prefix);

// out (BF16 [rows, hidden]) = the MLP of in (BF16 [rows, hidden]). The gate and up outputs and the
// activation are bf16, as vLLM stores them. Intermediate memory comes from `scratch` and is given
// back before returning; out must not overlap in.
Status mlp_forward(Backend& backend, const TensorView& out, const TensorView& in, const Mlp& mlp,
                   DeviceArena& scratch);

} // namespace cookillm
