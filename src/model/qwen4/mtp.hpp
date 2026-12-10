#pragma once

// The multi-token prediction (MTP) block the Qwen4 checkpoint carries after its trunk
// (blk.<layers>), as llama.cpp's qwen4exp graph_mtp runs it. For the token at position p and the
// trunk's residual streams h at position p - 1 (before the head mixer), it predicts the token at p
// + 1:
//
//   x       = eh_proj([ rms(embed(token)) * enorm ; rms(h) * hnorm per stream ])   per stream
//   streams = x, then one full-attention block with its own cache and experts, as a trunk layer
//   logits  = output(head mixer(streams)),  and streams are the h of the next draft
//
// rms(h) is one norm over the whole hc * hidden residual, not one per stream. The draft only
// proposes tokens: the trunk checks every one, so its precision changes how many are accepted,
// never which tokens a sequence gets.

#include "core/backend.hpp"
#include "core/device_arena.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"
#include "io/gguf_checkpoint.hpp"
#include "model/qwen4/attention.hpp"
#include "model/qwen4/config.hpp"
#include "model/qwen4/hyper_connection.hpp"
#include "model/qwen4/linear.hpp"
#include "model/qwen4/model.hpp"
#include "model/qwen4/moe.hpp"
#include "model/qwen4/step.hpp"

#include <cstddef>
#include <cstdint>

namespace cookillm::qwen4 {

struct Mtp {
  Matrix eh_proj;   // 2 * hidden to hidden
  TensorView enorm; // F32 [1, hidden]
  TensorView hnorm; // F32 [1, hc * hidden]
  Mixer attn_mixer; // the block, as a trunk layer with full attention
  Mixer ffn_mixer;
  Attention attention;
  Moe moe;
  Mixer head_mixer; // in place of the trunk's head mixer
};

// Whether the checkpoint carries an MTP block after the trunk config describes.
bool has_mtp(const GgufCheckpoint& checkpoint, const Config& config);

// Bytes of the `weights` arena load_mtp() fills.
std::size_t mtp_weight_bytes(const GgufCheckpoint& checkpoint, const Config& config);

Result<Mtp> load_mtp(Backend& backend, DeviceArena& weights, const GgufCheckpoint& checkpoint,
                     const Config& config);

// The bytes of scratch mtp_step() needs for `n` rows over a cache of `capacity` positions.
std::size_t mtp_scratch_bytes(const Backend& backend, const Model& model, const Mtp& mtp,
                              std::int64_t n, std::int64_t capacity);

// Queues the block for the step's rows: row i is `tokens[i]` at its slot and position in `step`,
// with h_in row i the trunk's (or the previous draft's) streams at the position before.
// Writes each row's key and value to `cache` at its position, the rows' streams after the block
// to `h_out`, and the logits of the rows `outputs` lists to `logits`.
//
//   tokens   I32 [n]
//   h_in     F32 [n, hc * hidden]
//   h_out    F32 [n, hc * hidden]; may be the same memory as h_in
//   outputs  I32 [k], rows of the step in order
//   logits   F32 [k, vocab]
Status mtp_step(Backend& backend, DeviceArena& scratch, const TensorView& logits,
                const TensorView& h_out, const TensorView& tokens, const TensorView& h_in,
                const TensorView& outputs, const Step& step, const Model& model, const Mtp& mtp,
                const AttentionCache& cache);

} // namespace cookillm::qwen4
