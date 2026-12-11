// The pieces of the lossy-checkpoint experiment that don't need the model: bf16 rounding,
// head selection, degrading a state, and the byte count.

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

#include "layers/layers.h"
#include "loader/config.h"
#include "research/lossy_checkpoint.h"
#include "state/state.h"

namespace bibbity {
namespace {

float from_bits(std::uint32_t b) { return std::bit_cast<float>(b); }

TEST(LossyCheckpoint, RoundToBf16IsNearestTiesToEven) {
    EXPECT_EQ(round_to_bf16(1.0f), 1.0f);  // already bf16
    EXPECT_EQ(round_to_bf16(-2.5f), -2.5f);
    // 1 + 2^-8 is exactly halfway between bf16 1.0 and 1 + 2^-7: ties to even (1.0).
    EXPECT_EQ(round_to_bf16(from_bits(0x3F808000u)), 1.0f);
    // 1 + 2^-7 + 2^-8 is halfway between an odd and an even bf16: rounds up to even.
    EXPECT_EQ(round_to_bf16(from_bits(0x3F818000u)), from_bits(0x3F820000u));
    // Just above halfway rounds up, just below rounds down.
    EXPECT_EQ(round_to_bf16(from_bits(0x3F808001u)), from_bits(0x3F810000u));
    EXPECT_EQ(round_to_bf16(from_bits(0x3F807FFFu)), 1.0f);
    EXPECT_TRUE(std::isnan(round_to_bf16(std::numeric_limits<float>::quiet_NaN())));
    EXPECT_EQ(round_to_bf16(std::numeric_limits<float>::infinity()),
              std::numeric_limits<float>::infinity());
}

TEST(LossyCheckpoint, KeepLongestPicksTheLongestHorizons) {
    const HeadHorizons h = {{1.0, 500.0}, {}, {30.0, 2.0}};  // layer 1 is attention
    const HeadMask half = keep_longest(h, 0.5);
    EXPECT_EQ(half[0], (std::vector<bool>{false, true}));
    EXPECT_TRUE(half[1].empty());
    EXPECT_EQ(half[2], (std::vector<bool>{true, false}));
    const HeadMask none = keep_longest(h, 0.0);
    EXPECT_EQ(none[0], (std::vector<bool>{false, false}));
    const HeadMask all = keep_longest(h, 1.0);
    EXPECT_EQ(all[2], (std::vector<bool>{true, true}));
}

ModelConfig tiny() {
    ModelConfig c;
    c.layers = {LayerType::DeltaNet, LayerType::Attention, LayerType::DeltaNet};
    c.n_heads = 1;
    c.n_kv_heads = 1;
    c.head_dim = 2;
    c.lin_k_heads = 2;
    c.lin_v_heads = 2;
    c.lin_k_dim = 2;
    c.lin_v_dim = 2;
    c.conv_kernel = 2;
    return c;
}

TEST(LossyCheckpoint, DegradeZeroesDroppedHeadsAndRoundsKeptOnes) {
    const ModelConfig c = tiny();
    ModelState s = make_state(c, 4);
    const float odd = from_bits(0x3F808001u);  // rounds to 1 + 2^-7 in bf16
    for (std::size_t l : {std::size_t{0}, std::size_t{2}}) {
        for (std::int64_t i = 0; i < s.delta[l].s.numel(); ++i) s.delta[l].s.data()[i] = odd;
        for (std::int64_t i = 0; i < s.delta[l].conv.numel(); ++i) s.delta[l].conv.data()[i] = odd;
    }
    const HeadMask keep = {{true, false}, {}, {false, true}};
    degrade_state(s, keep, true);
    const float* l0 = s.delta[0].s.data();  // [2 heads, 2, 2]
    for (int i = 0; i < 4; ++i) EXPECT_EQ(l0[i], from_bits(0x3F810000u)) << "kept head, rounded";
    for (int i = 4; i < 8; ++i) EXPECT_EQ(l0[i], 0.0f) << "dropped head";
    const float* l2 = s.delta[2].s.data();
    for (int i = 0; i < 4; ++i) EXPECT_EQ(l2[i], 0.0f);
    for (int i = 4; i < 8; ++i) EXPECT_EQ(l2[i], from_bits(0x3F810000u));
    EXPECT_EQ(s.delta[0].conv.data()[0], odd) << "conv state stays exact";
}

TEST(LossyCheckpoint, BytesCountKeptHeadsAndExactConv) {
    const ModelConfig c = tiny();  // per head 2 x 2 values; conv per layer 1 x qkv_dim
    const HeadMask keep = {{true, false}, {}, {true, true}};
    const std::int64_t conv = 2 * 1 * c.lin_qkv_dim() * 4;
    EXPECT_EQ(lossy_bytes(c, keep, false), 3 * 4 * 4 + conv);
    EXPECT_EQ(lossy_bytes(c, keep, true), 3 * 4 * 2 + conv);
}


TEST(LossyCheckpoint, HorizonMaskSelectsShortHeads) {
    const HeadHorizons h = {{1.0, 500.0}, {}, {4.0, 4.5}};
    const HeadMask m = heads_with_horizon_at_most(h, 4.0);
    EXPECT_EQ(m[0], (std::vector<bool>{true, false}));
    EXPECT_TRUE(m[1].empty());
    EXPECT_EQ(m[2], (std::vector<bool>{true, false}));
}

TEST(LossyCheckpoint, ReplayBytesCountStateLogAndConv) {
    const ModelConfig c = tiny();  // per head: state 2 x 2 = 4 values, log entry 2 + 2 + 2 = 6
    const HeadMask keep = {{true, false}, {}, {false, false}};
    const HeadMask replay = {{false, true}, {}, {true, true}};
    const std::int64_t conv = 2 * 1 * c.lin_qkv_dim() * 4;
    EXPECT_EQ(replay_bytes(c, keep, replay, 5, false), 1 * 4 * 4 + 3 * 5 * 6 * 4 + conv);
    EXPECT_EQ(replay_bytes(c, keep, replay, 5, true), 1 * 4 * 2 + 3 * 5 * 6 * 2 + conv);
    EXPECT_EQ(replay_bytes(c, keep, replay, 0, true), 1 * 4 * 2 + conv);
}

TEST(LossyCheckpoint, ResetDiscardsWrappedRecurrenceHistory) {
    ModelConfig c = tiny();
    c.layers = {LayerType::DeltaNet};
    c.hidden = 2;
    constexpr std::int64_t kLogSlots = 3;
    ModelState reused = make_state(c, 8);
    ModelState fresh = make_state(c, 8);
    enable_recurrence_log(reused, kLogSlots);
    enable_recurrence_log(fresh, kLogSlots);

    DeltaNetWeights w;
    Tensor qkv({c.lin_qkv_dim(), c.hidden});
    std::fill_n(qkv.data(), qkv.numel(), 0.5f);
    w.in_proj_qkv = Weight::f32(std::move(qkv));
    w.in_proj_z = Weight::f32(Tensor::zeros({c.lin_v_heads * c.lin_v_dim, c.hidden}));
    w.in_proj_a = Weight::f32(Tensor::zeros({c.lin_v_heads, c.hidden}));
    w.in_proj_b = Weight::f32(Tensor::zeros({c.lin_v_heads, c.hidden}));
    w.conv = Tensor({c.lin_qkv_dim(), c.conv_kernel});
    std::fill_n(w.conv.data(), w.conv.numel(), 0.5f);
    w.dt_bias = Tensor::zeros({c.lin_v_heads});
    w.a_log = Tensor::zeros({c.lin_v_heads});
    w.norm = Tensor::zeros({c.lin_v_dim});
    w.out_proj = Weight::f32(Tensor::zeros({c.hidden, c.lin_v_heads * c.lin_v_dim}));

    constexpr std::int64_t kOldTokens = kLogSlots + 1;
    Arena arena(1024);
    Tensor old_input({kOldTokens, c.hidden});
    std::fill_n(old_input.data(), old_input.numel(), 1.0f);
    Tensor old_out({kOldTokens, c.hidden});
    layers::deltanet_forward(w, c, old_input.view(), reused.delta[0], old_out.view(), arena);
    ASSERT_EQ(reused.delta[0].logged, kOldTokens);

    reset_state(reused);
    EXPECT_EQ(reused.delta[0].logged, 0);
    ASSERT_EQ(reused.delta[0].log.shape(0), kLogSlots);

    Tensor input({1, c.hidden});
    std::fill_n(input.data(), input.numel(), 0.5f);
    Tensor out({1, c.hidden});
    for (ModelState* st : {&reused, &fresh}) {
        layers::deltanet_forward(w, c, input.view(), st->delta[0], out.view(), arena);
        EXPECT_EQ(st->delta[0].logged, 1);
    }

    const Tensor& expected = fresh.delta[0].s;
    ASSERT_NE(expected.data()[0], 0.0f);
    const HeadMask replay = {{true, true}};
    replay_heads(reused, replay, kLogSlots, false);
    const Tensor& actual = reused.delta[0].s;
    EXPECT_TRUE(std::equal(actual.data(), actual.data() + actual.numel(), expected.data()))
        << "replayed first entry " << actual.data()[0] << ", expected " << expected.data()[0];
}

}  // namespace
}  // namespace bibbity
