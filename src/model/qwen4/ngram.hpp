#pragma once

// Qwen4's n-gram hash embedding: each token hashes the n-grams that end at it into rows of one
// large table, which stays in the memory-mapped checkpoint file on the host; the rows are gathered
// there and only they go to the device. The block then adds them into the hyper-connection
// streams of one layer, see kernels/ngram_embedding.hpp.
//
// The hash, for n = 2 up to ngram_size, with ctx[0] the token and ctx[s] the token s positions
// back:
//
//   mixed_n = (ctx[0] * m[0]) xor ... xor (ctx[n-1] * m[n-1])        in uint64, wrapping
//   row     = mixed_n % vocab[h] + offset[h], for the heads_per_ngram heads h of length n
//
// An end-of-text token among the predecessors, or a position before the sequence start, reads as
// the end-of-text token, and so does every older one; the token's own value is never replaced.

#include "core/backend.hpp"
#include "core/device_arena.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"
#include "io/gguf_checkpoint.hpp"
#include "model/qwen4/config.hpp"
#include "model/qwen4/linear.hpp"
#include "model/qwen4/step.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace cookillm::qwen4 {

struct Ngram {
  Matrix key;            // ngram width to hc * hidden
  Matrix value;          // ngram width to hidden
  TensorView norm_key;   // F32 [hc, hidden]
  TensorView norm_query; // F32 [hc, hidden]
  TensorView norm_conv;  // F32 [hc, hidden]
  TensorView conv;       // F32 [hc * hidden, conv kernel]
  // The table, BF16 [rows, head_dim], in the mapped file `table_file`.
  std::span<const std::byte> table;
  std::int64_t table_rows = 0;
  const MappedFile* table_file = nullptr;
};

// The convolution history per sequence slot.
struct NgramState {
  TensorView conv; // F32 [slots, hc * hidden, (conv kernel - 1) * ngram_size]
};

Result<Ngram> load_ngram(Backend& backend, DeviceArena& arena, const GgufCheckpoint& checkpoint,
                         const Config& config);

Result<NgramState> create_ngram_state(Backend& backend, DeviceArena& arena, const Config& config,
                                      std::int64_t slots);

std::size_t ngram_state_bytes(const Config& config, std::int64_t slots);

// The table rows of one token: `history` holds the tokens before it in its sequence, oldest
// first (only the last ngram_size - 1 are read; fewer means the sequence starts there).
std::vector<std::int32_t> ngram_rows(std::int32_t token, std::span<const std::int32_t> history,
                                     const NgramConfig& config);

// The mapped file that holds the checkpoint's n-gram table, or null when it has none.
const MappedFile* ngram_table_file(const GgufCheckpoint& checkpoint);

// Starts reading the table pages that hold `rows` (ngram_rows of a step's tokens, together), so
// that ngram_embedding on them finds them in memory: the reads of pages not yet there overlap,
// instead of each gather waiting on its own.
Status prefetch_ngram_rows(std::span<const std::int32_t> rows, const Ngram& layer,
                           const NgramConfig& config);

// The gathered embedding of one token, F32 [heads * head_dim], head by head.
std::vector<float> ngram_embedding(std::span<const std::int32_t> rows, const Ngram& layer,
                                   const NgramConfig& config);

// The most scratch ngram_decode holds at once for a step of n rows.
std::size_t ngram_scratch_bytes(const Backend& backend, const Ngram& layer, std::int64_t n,
                                const Config& config);

// Adds the block into `streams` (F32 [n, hc, hidden]); `embedding` (F32 [n, ngram width]) holds
// each token's gathered rows. `after`, when given (a state of at least n slots), takes each row's
// slot state just after that row, in its slot of the same index.
Status ngram_decode(Backend& backend, DeviceArena& scratch, const TensorView& streams,
                    const TensorView& embedding, const Ngram& layer, const NgramState& state,
                    const Step& step, const Config& config, const NgramState* after = nullptr);

} // namespace cookillm::qwen4
