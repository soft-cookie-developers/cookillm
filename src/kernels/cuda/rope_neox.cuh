#pragma once

// The NEOX rotary embedding of one pair of values, shared by the kernels that rotate heads so
// that they rotate them the same way: values i and i + rotary_dim / 2 of a head are turned by
// position * base^(-2 i / rotary_dim).

namespace cookillm::cuda {

// theta_scale is base^(-2 / rotary_dim).
__device__ inline void rope_neox_pair(float& x0, float& x1, float position, int i,
                                      float theta_scale) {
  const float theta = position * powf(theta_scale, static_cast<float>(i));
  const float c = cosf(theta);
  const float s = sinf(theta);
  // The roundings are spelled out: left to the compiler, which product an fma absorbs depends
  // on the code around the call, and the results differ in the last bit.
  const float a = x0;
  const float b = x1;
  x0 = __fmaf_rn(a, c, -__fmul_rn(b, s));
  x1 = __fmaf_rn(a, s, __fmul_rn(b, c));
}

} // namespace cookillm::cuda
