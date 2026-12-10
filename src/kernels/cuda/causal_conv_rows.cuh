#pragma once

// A causal convolution over a step's rows with a state per slot, by row: each output reads the
// inputs of its run's earlier rows from the step and the rest from the state as the step found
// it, so rows are independent and the state moves on after them. A slot's rows are adjacent and
// in order (qwen4::prepare_step), so a row's run is the rows just before it with its slot.
//
// The state of a slot and channel holds the slot's last `history` inputs, oldest first.

#include <cstdint>

namespace cookillm::cuda {

// The most history a state holds.
inline constexpr int kMaxConvHistory = 16;

// Rows of the step before row t that continue t's run, at most `history`.
__device__ inline int run_before(const std::int32_t* slots, std::int64_t t, int history) {
  int k = 0;
  while (k < history && t - k - 1 >= 0 && slots[t - k - 1] == slots[t]) {
    ++k;
  }
  return k;
}

// The input `lag` rows before row t (lag 1 is the row just before; 1 <= lag <= history) of
// channel c: from the step while t's run reaches back that far (`before` rows), from the state
// `h` past that.
__device__ inline float conv_input(const float* in, std::int64_t in_stride, const float* h,
                                   std::int64_t t, std::int64_t c, int lag, int before,
                                   int history) {
  return lag <= before ? in[(t - lag) * in_stride + c] : h[history - (lag - before)];
}

// The state of channel c just after row t, its last `history` inputs oldest first, into `dst`:
// t's run's inputs from the step and those from before the run from the slot's state `h` as the
// step found it.
__device__ inline void conv_window_after(const float* in, std::int64_t in_stride, const float* h,
                                         std::int64_t t, std::int64_t c, int before, int history,
                                         float* dst) {
  for (int i = 0; i < history; ++i) {
    const int lag = history - 1 - i;
    dst[i] =
        lag == 0 ? in[t * in_stride + c] : conv_input(in, in_stride, h, t, c, lag, before, history);
  }
}

// For row t, the last of its run, and channel c: replace the slot's state with the run's last
// `history` inputs, taking those from before the run from the state as it was. Rows that end no
// run, and rows of a slot outside the state, leave it.
__device__ inline void advance_conv_state(const float* in, std::int64_t in_stride, float* state,
                                          std::int64_t slot_count, const std::int32_t* slots,
                                          std::int64_t channels, int history, std::int64_t t,
                                          std::int64_t c, std::int64_t n) {
  const std::int32_t slot = slots[t];
  if (slot < 0 || slot >= slot_count || (t + 1 < n && slots[t + 1] == slot)) {
    return;
  }
  const int before = run_before(slots, t, history);
  float* h = state + (slot * channels + c) * history;
  float next[kMaxConvHistory];
  conv_window_after(in, in_stride, h, t, c, before, history, next);
  for (int i = 0; i < history; ++i) {
    h[i] = next[i];
  }
}

} // namespace cookillm::cuda
