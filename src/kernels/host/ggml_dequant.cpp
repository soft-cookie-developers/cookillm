// Host dequantization of ggml block formats. The per-type loops are ported from the
// dequantize_row_* functions in ggml/src/ggml-quants.c of llama.cpp (commit 7c02357), copyright
// the ggml authors, MIT License (see third_party/ggml/LICENSE). The arithmetic and its order are
// ggml's, so results match ggml's CPU backend bit for bit. Block layouts and lookup tables come
// from the unmodified third_party/ggml/include/ggml/ggml-common.h.

#include "kernels/host/ggml_dequant.hpp"

#include "core/half.hpp"

#include <cstdint>
#include <cstring>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include <ggml/ggml-common.h>

namespace cookillm::host {
namespace {

float fp16(ggml_half bits) {
  return f16_bits_to_float(bits);
}

void get_scale_min_k4(int j, const std::uint8_t* q, std::uint8_t* d, std::uint8_t* m) {
  if (j < 4) {
    *d = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *d = static_cast<std::uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
    *m = static_cast<std::uint8_t>((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
  }
}

void dequantize_row_q8_0(const block_q8_0* x, float* y, std::int64_t k) {
  const std::int64_t nb = k / QK8_0;
  for (std::int64_t i = 0; i < nb; i++) {
    const float d = fp16(x[i].d);
    for (int j = 0; j < QK8_0; ++j) {
      y[i * QK8_0 + j] = x[i].qs[j] * d;
    }
  }
}

void dequantize_row_q4_K(const block_q4_K* x, float* y, std::int64_t k) {
  const std::int64_t nb = k / QK_K;
  for (std::int64_t i = 0; i < nb; i++) {
    const std::uint8_t* q = x[i].qs;
    const float d = fp16(x[i].data.data.d);
    const float min = fp16(x[i].data.data.dmin);
    int is = 0;
    std::uint8_t sc, m;
    for (int j = 0; j < QK_K; j += 64) {
      get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
      const float d1 = d * sc;
      const float m1 = min * m;
      get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
      const float d2 = d * sc;
      const float m2 = min * m;
      for (int l = 0; l < 32; ++l) {
        *y++ = d1 * (q[l] & 0xF) - m1;
      }
      for (int l = 0; l < 32; ++l) {
        *y++ = d2 * (q[l] >> 4) - m2;
      }
      q += 32;
      is += 2;
    }
  }
}

void dequantize_row_q5_K(const block_q5_K* x, float* y, std::int64_t k) {
  const std::int64_t nb = k / QK_K;
  for (std::int64_t i = 0; i < nb; i++) {
    const std::uint8_t* ql = x[i].qs;
    const std::uint8_t* qh = x[i].qh;
    const float d = fp16(x[i].data.data.d);
    const float min = fp16(x[i].data.data.dmin);
    int is = 0;
    std::uint8_t sc, m;
    std::uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < QK_K; j += 64) {
      get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
      const float d1 = d * sc;
      const float m1 = min * m;
      get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
      const float d2 = d * sc;
      const float m2 = min * m;
      for (int l = 0; l < 32; ++l) {
        *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
      }
      for (int l = 0; l < 32; ++l) {
        *y++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
      }
      ql += 32;
      is += 2;
      u1 = static_cast<std::uint8_t>(u1 << 2);
      u2 = static_cast<std::uint8_t>(u2 << 2);
    }
  }
}

void dequantize_row_q6_K(const block_q6_K* x, float* y, std::int64_t k) {
  const std::int64_t nb = k / QK_K;
  for (std::int64_t i = 0; i < nb; i++) {
    const float d = fp16(x[i].d);
    const std::uint8_t* ql = x[i].ql;
    const std::uint8_t* qh = x[i].qh;
    const std::int8_t* sc = x[i].scales;
    for (int n = 0; n < QK_K; n += 128) {
      for (int l = 0; l < 32; ++l) {
        const int is = l / 16;
        const auto q1 = static_cast<std::int8_t>(
            static_cast<std::int8_t>((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
        const auto q2 = static_cast<std::int8_t>(
            static_cast<std::int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
        const auto q3 = static_cast<std::int8_t>(
            static_cast<std::int8_t>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
        const auto q4 = static_cast<std::int8_t>(
            static_cast<std::int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
        y[l + 0] = d * sc[is + 0] * q1;
        y[l + 32] = d * sc[is + 2] * q2;
        y[l + 64] = d * sc[is + 4] * q3;
        y[l + 96] = d * sc[is + 6] * q4;
      }
      y += 128;
      ql += 64;
      qh += 32;
      sc += 8;
    }
  }
}

void dequantize_row_iq2_xxs(const block_iq2_xxs* x, float* y, std::int64_t k) {
  const std::int64_t nb = k / QK_K;
  std::uint32_t aux32[2];
  const auto* aux8 = reinterpret_cast<const std::uint8_t*>(aux32);
  for (std::int64_t i = 0; i < nb; i++) {
    const float d = fp16(x[i].d);
    for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
      std::memcpy(aux32, x[i].qs + 4 * ib32, 2 * sizeof(std::uint32_t));
      const float db = d * (0.5f + (aux32[1] >> 28)) * 0.25f;
      for (int l = 0; l < 4; ++l) {
        const auto* grid = reinterpret_cast<const std::uint8_t*>(iq2xxs_grid + aux8[l]);
        const std::uint8_t signs = ksigns_iq2xs[(aux32[1] >> 7 * l) & 127];
        for (int j = 0; j < 8; ++j) {
          y[j] = db * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
        }
        y += 8;
      }
    }
  }
}

void dequantize_row_iq2_xs(const block_iq2_xs* x, float* y, std::int64_t k) {
  const std::int64_t nb = k / QK_K;
  float db[2];
  for (std::int64_t i = 0; i < nb; i++) {
    const float d = fp16(x[i].d);
    for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
      db[0] = d * (0.5f + (x[i].scales[ib32] & 0xf)) * 0.25f;
      db[1] = d * (0.5f + (x[i].scales[ib32] >> 4)) * 0.25f;
      for (int l = 0; l < 4; ++l) {
        const auto* grid =
            reinterpret_cast<const std::uint8_t*>(iq2xs_grid + (x[i].qs[4 * ib32 + l] & 511));
        const std::uint8_t signs = ksigns_iq2xs[x[i].qs[4 * ib32 + l] >> 9];
        for (int j = 0; j < 8; ++j) {
          y[j] = db[l / 2] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
        }
        y += 8;
      }
    }
  }
}

void dequantize_row_iq2_s(const block_iq2_s* x, float* y, std::int64_t k) {
  const std::int64_t nb = k / QK_K;
  float db[2];
  for (std::int64_t i = 0; i < nb; i++) {
    const float d = fp16(x[i].d);
    const std::uint8_t* qs = x[i].qs;
    const std::uint8_t* qh = x[i].qh;
    const std::uint8_t* signs = qs + QK_K / 8;
    for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
      db[0] = d * (0.5f + (x[i].scales[ib32] & 0xf)) * 0.25f;
      db[1] = d * (0.5f + (x[i].scales[ib32] >> 4)) * 0.25f;
      for (int l = 0; l < 4; ++l) {
        const float dl = db[l / 2];
        const auto* grid = reinterpret_cast<const std::uint8_t*>(
            iq2s_grid + (qs[l] | (qh[ib32] << (8 - 2 * l) & 0x300)));
        for (int j = 0; j < 8; ++j) {
          y[j] = dl * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f);
        }
        y += 8;
      }
      qs += 4;
      signs += 4;
    }
  }
}

void dequantize_row_iq3_xxs(const block_iq3_xxs* x, float* y, std::int64_t k) {
  const std::int64_t nb = k / QK_K;
  std::uint32_t aux32;
  for (std::int64_t i = 0; i < nb; i++) {
    const float d = fp16(x[i].d);
    const std::uint8_t* qs = x[i].qs;
    const std::uint8_t* scales_and_signs = qs + QK_K / 4;
    for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
      std::memcpy(&aux32, scales_and_signs + 4 * ib32, sizeof(std::uint32_t));
      const float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
      for (int l = 0; l < 4; ++l) {
        const std::uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * l) & 127];
        const auto* grid1 = reinterpret_cast<const std::uint8_t*>(iq3xxs_grid + qs[2 * l + 0]);
        const auto* grid2 = reinterpret_cast<const std::uint8_t*>(iq3xxs_grid + qs[2 * l + 1]);
        for (int j = 0; j < 4; ++j) {
          y[j + 0] = db * grid1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
          y[j + 4] = db * grid2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
        }
        y += 8;
      }
      qs += 8;
    }
  }
}

void dequantize_row_iq3_s(const block_iq3_s* x, float* y, std::int64_t k) {
  const std::int64_t nb = k / QK_K;
  for (std::int64_t i = 0; i < nb; i++) {
    const float d = fp16(x[i].d);
    const std::uint8_t* qs = x[i].qs;
    const std::uint8_t* qh = x[i].qh;
    const std::uint8_t* signs = x[i].signs;
    for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
      const float db1 = d * (1 + 2 * (x[i].scales[ib32 / 2] & 0xf));
      const float db2 = d * (1 + 2 * (x[i].scales[ib32 / 2] >> 4));
      for (int l = 0; l < 4; ++l) {
        const auto* grid1 = reinterpret_cast<const std::uint8_t*>(
            iq3s_grid + (qs[2 * l + 0] | ((qh[0] << (8 - 2 * l)) & 256)));
        const auto* grid2 = reinterpret_cast<const std::uint8_t*>(
            iq3s_grid + (qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256)));
        for (int j = 0; j < 4; ++j) {
          y[j + 0] = db1 * grid1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
          y[j + 4] = db1 * grid2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
        }
        y += 8;
      }
      qs += 8;
      signs += 4;
      for (int l = 0; l < 4; ++l) {
        const auto* grid1 = reinterpret_cast<const std::uint8_t*>(
            iq3s_grid + (qs[2 * l + 0] | ((qh[1] << (8 - 2 * l)) & 256)));
        const auto* grid2 = reinterpret_cast<const std::uint8_t*>(
            iq3s_grid + (qs[2 * l + 1] | ((qh[1] << (7 - 2 * l)) & 256)));
        for (int j = 0; j < 4; ++j) {
          y[j + 0] = db2 * grid1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
          y[j + 4] = db2 * grid2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
        }
        y += 8;
      }
      qh += 2;
      qs += 8;
      signs += 4;
    }
  }
}

void dequantize_row_iq1_m(const block_iq1_m* x, float* y, std::int64_t k) {
  const std::int64_t nb = k / QK_K;
  float delta[4];
  std::uint16_t idx[4];
  for (std::int64_t i = 0; i < nb; i++) {
    std::uint16_t sc[4];
    std::memcpy(sc, x[i].scales, sizeof(sc));
    const auto scale_bits = static_cast<std::uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) |
                                                       ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
    const float d = f16_bits_to_float(scale_bits);
    const std::uint8_t* qs = x[i].qs;
    const std::uint8_t* qh = x[i].qh;
    for (int ib = 0; ib < QK_K / 32; ++ib) {
      const float dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
      const float dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
      idx[0] = static_cast<std::uint16_t>(qs[0] | ((qh[0] << 8) & 0x700));
      idx[1] = static_cast<std::uint16_t>(qs[1] | ((qh[0] << 4) & 0x700));
      idx[2] = static_cast<std::uint16_t>(qs[2] | ((qh[1] << 8) & 0x700));
      idx[3] = static_cast<std::uint16_t>(qs[3] | ((qh[1] << 4) & 0x700));
      delta[0] = qh[0] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA;
      delta[1] = qh[0] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA;
      delta[2] = qh[1] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA;
      delta[3] = qh[1] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA;
      for (int l = 0; l < 2; ++l) {
        const auto* grid = reinterpret_cast<const std::int8_t*>(iq1s_grid + idx[l]);
        for (int j = 0; j < 8; ++j) {
          y[j] = dl1 * (grid[j] + delta[l]);
        }
        y += 8;
      }
      for (int l = 2; l < 4; ++l) {
        const auto* grid = reinterpret_cast<const std::int8_t*>(iq1s_grid + idx[l]);
        for (int j = 0; j < 8; ++j) {
          y[j] = dl2 * (grid[j] + delta[l]);
        }
        y += 8;
      }
      qs += 4;
      qh += 2;
    }
  }
}

void dequantize_row_iq4_xs(const block_iq4_xs* x, float* y, std::int64_t k) {
  const std::int64_t nb = k / QK_K;
  for (std::int64_t i = 0; i < nb; i++) {
    const std::uint8_t* qs = x[i].qs;
    const float d = fp16(x[i].d);
    for (int ib = 0; ib < QK_K / 32; ++ib) {
      const int ls =
          ((x[i].scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((x[i].scales_h >> 2 * ib) & 3) << 4);
      const float dl = d * (ls - 32);
      for (int j = 0; j < 16; ++j) {
        y[j + 0] = dl * kvalues_iq4nl[qs[j] & 0xf];
        y[j + 16] = dl * kvalues_iq4nl[qs[j] >> 4];
      }
      y += 32;
      qs += 16;
    }
  }
}

template <typename Block>
void dequantize_rows(void (*row)(const Block*, float*, std::int64_t), const TensorView& out,
                     const TensorView& blocks) {
  const std::int64_t rows = out.shape()[0];
  const std::int64_t cols = out.shape()[1];
  const std::int64_t row_bytes = blocks.shape()[1];
  const auto* in = static_cast<const std::uint8_t*>(blocks.data());
  auto* y = static_cast<float*>(out.data());
  for (std::int64_t r = 0; r < rows; ++r) {
    row(reinterpret_cast<const Block*>(in + r * row_bytes), y + r * cols, cols);
  }
}

} // namespace

void dequantize_ggml(const TensorView& out, const TensorView& blocks, GgmlType type) {
  switch (type) {
  case GgmlType::kQ8_0:
    return dequantize_rows(dequantize_row_q8_0, out, blocks);
  case GgmlType::kQ4_K:
    return dequantize_rows(dequantize_row_q4_K, out, blocks);
  case GgmlType::kQ5_K:
    return dequantize_rows(dequantize_row_q5_K, out, blocks);
  case GgmlType::kQ6_K:
    return dequantize_rows(dequantize_row_q6_K, out, blocks);
  case GgmlType::kIQ1_M:
    return dequantize_rows(dequantize_row_iq1_m, out, blocks);
  case GgmlType::kIQ2_XXS:
    return dequantize_rows(dequantize_row_iq2_xxs, out, blocks);
  case GgmlType::kIQ2_XS:
    return dequantize_rows(dequantize_row_iq2_xs, out, blocks);
  case GgmlType::kIQ2_S:
    return dequantize_rows(dequantize_row_iq2_s, out, blocks);
  case GgmlType::kIQ3_XXS:
    return dequantize_rows(dequantize_row_iq3_xxs, out, blocks);
  case GgmlType::kIQ3_S:
    return dequantize_rows(dequantize_row_iq3_s, out, blocks);
  case GgmlType::kIQ4_XS:
    return dequantize_rows(dequantize_row_iq4_xs, out, blocks);
  default:
    return;
  }
}

} // namespace cookillm::host
