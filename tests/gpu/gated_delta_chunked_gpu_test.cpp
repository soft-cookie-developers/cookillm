// gated_delta_chunked_f32 on the GPU against llama.cpp's own gated delta rule over runs of one
// sequence's tokens (its chunked kernel at these sizes), bit for bit: the output rows and the
// state after the run. Built only with COOKILLM_GPU_TESTS and labelled "gpu"; needs
// COOKILLM_GGUF_PATH and COOKILLM_REF_DIR in host.env and references from
// tools/ref/make_gdn_refs.sh.

#include "core/cuda_backend.hpp"
#include "core/device_arena.hpp"
#include "kernels/gated_delta_chunked.hpp"
#include "support/gdn_refs.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

// The state's slots; the run's sequence is in the middle one, so a slot before and after it can be
// seen to stay as they were.
constexpr std::int64_t kSlots = 3;
constexpr std::int32_t kSlot = 1;

class GatedDeltaChunkedGpuTest : public ::testing::Test {
protected:
  void SetUp() override {
    Result<testing::GdnRef> ref = testing::load_gdn_ref();
    if (!ref.is_ok()) {
      GTEST_SKIP() << ref.status().message();
    }
    ref_ = std::move(ref).value();
    if (!gated_delta_chunked_supported(cuda_, ref_.key_heads, ref_.value_heads, ref_.dim)) {
      GTEST_SKIP() << "the chunked kernel does not run on this device";
    }
  }

  TensorView upload(const std::vector<float>& values, const Dims& shape) {
    void* device = arena_.allocate(values.size() * sizeof(float)).value();
    EXPECT_TRUE(cuda_.copy_to_device(device, values.data(), values.size() * sizeof(float)).is_ok());
    return TensorView::contiguous(device, DType::kF32, shape, Device::kCuda).value();
  }

  std::vector<float> download(const TensorView& view, std::size_t count) {
    std::vector<float> values(count);
    EXPECT_TRUE(cuda_.copy_to_host(values.data(), view.data(), count * sizeof(float)).is_ok());
    EXPECT_TRUE(cuda_.synchronize().is_ok());
    return values;
  }

  static std::size_t count_differences(const std::vector<float>& got, const float* expected,
                                       std::size_t count) {
    std::size_t differ = 0;
    for (std::size_t i = 0; i < count; ++i) {
      differ += std::memcmp(&got[i], &expected[i], sizeof(float)) != 0 ? 1 : 0;
    }
    return differ;
  }

  struct Inputs {
    TensorView conv, ba, dt_bias, a, state, slots, out, workspace;
  };

  // The case's inputs on the device, with the starting state in slot kSlot of kSlots and the other
  // slots filled with `fill`, and every row in `slot`.
  Inputs inputs(const testing::GdnCase& c, std::int32_t slot, float fill) {
    Inputs in;
    const std::int64_t state_size = ref_.value_heads * ref_.dim * ref_.dim;
    std::vector<float> states(static_cast<std::size_t>(kSlots * state_size), fill);
    std::copy(c.state.values.begin(), c.state.values.end(),
              states.begin() + static_cast<std::ptrdiff_t>(kSlot * state_size));
    in.conv = upload(c.conv.values, Dims({c.n, c.conv.shape[1]}));
    in.ba = upload(c.ba.values, Dims({c.n, 2 * ref_.value_heads}));
    in.dt_bias = upload(ref_.dt_bias, Dims({ref_.value_heads}));
    in.a = upload(ref_.a, Dims({ref_.value_heads}));
    in.state = upload(states, Dims({kSlots, ref_.value_heads, ref_.dim, ref_.dim}));
    std::vector<std::int32_t> slots(static_cast<std::size_t>(c.n), slot);
    void* slot_data = arena_.allocate(slots.size() * sizeof(std::int32_t)).value();
    EXPECT_TRUE(
        cuda_.copy_to_device(slot_data, slots.data(), slots.size() * sizeof(std::int32_t)).is_ok());
    in.slots = TensorView::contiguous(slot_data, DType::kI32, Dims({c.n}), Device::kCuda).value();
    void* out =
        arena_.allocate(static_cast<std::size_t>(c.n * ref_.value_heads * ref_.dim) * sizeof(float))
            .value();
    in.out = TensorView::contiguous(out, DType::kF32, Dims({c.n, ref_.value_heads, ref_.dim}),
                                    Device::kCuda)
                 .value();
    const std::int64_t bytes =
        gated_delta_chunked_workspace_bytes(c.n, ref_.key_heads, ref_.value_heads, ref_.dim);
    in.workspace = TensorView::contiguous(arena_.allocate(static_cast<std::size_t>(bytes)).value(),
                                          DType::kU8, Dims({bytes}), Device::kCuda)
                       .value();
    return in;
  }

  Status run(const Inputs& in) {
    return gated_delta_chunked_f32(cuda_, in.out, in.conv, in.ba, in.dt_bias, in.a, in.state,
                                   in.slots, ref_.key_heads, ref_.eps, in.workspace);
  }

  CudaBackend cuda_ = CudaBackend::create().value();
  DeviceArena arena_ = DeviceArena::create(cuda_.allocator(), std::size_t{512} << 20).value();
  testing::GdnRef ref_;
};

TEST_F(GatedDeltaChunkedGpuTest, MatchesLlamaCppBitForBit) {
  constexpr float kFill = 0.25f;
  for (const testing::GdnCase& c : ref_.cases) {
    SCOPED_TRACE(std::to_string(c.n) + " tokens");
    const Inputs in = inputs(c, kSlot, kFill);
    const Status status = run(in);
    ASSERT_TRUE(status.is_ok()) << status.to_string();
    const std::vector<float> out = download(in.out, c.out.values.size());
    EXPECT_EQ(count_differences(out, c.out.values.data(), out.size()), 0u)
        << "of " << out.size() << " output values";
    const std::size_t state_size = c.state_out.values.size();
    const std::vector<float> states = download(in.state, kSlots * state_size);
    const std::vector<float> after(states.begin() + kSlot * state_size,
                                   states.begin() + (kSlot + 1) * state_size);
    EXPECT_EQ(count_differences(after, c.state_out.values.data(), state_size), 0u)
        << "of " << state_size << " state values";
    for (std::int64_t other : {std::int64_t{0}, std::int64_t{2}}) {
      const std::vector<float> fill(state_size, kFill);
      const std::vector<float> kept(states.begin() + other * state_size,
                                    states.begin() + (other + 1) * state_size);
      EXPECT_EQ(count_differences(kept, fill.data(), state_size), 0u) << "slot " << other;
    }
    arena_.reset();
  }
}

// A slot outside the state gives NaN rows and leaves every state as it was.
TEST_F(GatedDeltaChunkedGpuTest, ASlotOutsideTheStateGivesNaNAndKeepsTheStates) {
  constexpr float kFill = 0.25f;
  const testing::GdnCase& c = ref_.cases.front();
  const Inputs in = inputs(c, static_cast<std::int32_t>(kSlots), kFill);
  const std::size_t state_size = c.state.values.size();
  const std::vector<float> before = download(in.state, kSlots * state_size);
  ASSERT_TRUE(run(in).is_ok());
  const std::vector<float> out = download(in.out, c.out.values.size());
  for (float v : out) {
    ASSERT_TRUE(std::isnan(v));
  }
  const std::vector<float> after = download(in.state, kSlots * state_size);
  EXPECT_EQ(count_differences(after, before.data(), after.size()), 0u);
}

TEST_F(GatedDeltaChunkedGpuTest, RefusesFewerTokensThanTheKernelTakes) {
  const testing::GdnCase& c = ref_.cases.front();
  const Inputs in = inputs(c, kSlot, 0.0f);
  const std::int64_t n = kGatedDeltaChunkedMinTokens - 1;
  const Inputs part{
      in.conv.narrow(0, 0, n).value(),  in.ba.narrow(0, 0, n).value(),  in.dt_bias,  in.a, in.state,
      in.slots.narrow(0, 0, n).value(), in.out.narrow(0, 0, n).value(), in.workspace};
  EXPECT_EQ(run(part).code(), StatusCode::kInvalidArgument);
}

} // namespace
} // namespace cookillm
