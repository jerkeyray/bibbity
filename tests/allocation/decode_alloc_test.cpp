// A decode step makes zero heap allocations. Everything it needs was allocated once
// up front: the weights, the ModelState (caches, DeltaNet state), the Workspace (arena,
// positions buffer) and the logits. Counted with the replaced operator new (see
// src/counting/), so any hidden allocation, a std::string, a vector growing, a temporary
// Tensor, fails this test.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>

#include "counting/alloc_counter.h"
#include "loader/config.h"
#include "loader/safetensors.h"
#include "model/forward.h"
#include "model/weights.h"
#include "model/speculative.h"
#include "runtime/trace.h"
#include "state/state.h"
#include "test_paths.h"

namespace bibbity {
namespace {

using test::AllocCounter;

TEST(DecodeAlloc, DecodeStepAllocatesNothing) {
    const std::string dir = test::model_dir();
    BIBBITY_SKIP_UNLESS_EXISTS(dir + "/config.json");
    Result<ModelConfig> cfg = load_config(dir);
    ASSERT_TRUE(cfg.ok()) << cfg.error();
    Result<std::string> path = find_checkpoint(dir);
    ASSERT_TRUE(path.ok()) << path.error();
    Result<Safetensors> st = Safetensors::open(path.value());
    ASSERT_TRUE(st.ok()) << st.error();
    Result<ModelWeights> w = load_weights(st.value(), cfg.value());
    ASSERT_TRUE(w.ok()) << w.error();
    const ModelConfig& c = cfg.value();

    constexpr std::int64_t kCtx = 64;
    ModelState state = make_state(c, kCtx);
    Workspace ws = make_workspace(c, kDefaultChunk, kCtx);
    Tensor logits({c.vocab});
    const std::int32_t prompt[] = {760, 6511, 314};  // "The capital of"
    forward(w.value(), c, prompt, state, ws, logits.view());

    // Two decode steps: the first and a later one (the KV cache has grown, a new block
    // boundary isn't crossed yet; any lazily-grown buffer would show up here).
    for (int step = 0; step < 2; ++step) {
        const std::int32_t one[] = {argmax(logits.view())};
        AllocCounter counter;
        forward(w.value(), c, one, state, ws, logits.view());
        const std::int64_t allocs = counter.allocs();
        EXPECT_EQ(allocs, 0) << "decode step " << step << " allocated";
    }

    // With the trace on too: recording must not allocate inside the step either, once the
    // trace has seen each op (enable() reserves room for all of them).
    trace().enable(true);
    {
        const std::int32_t one[] = {argmax(logits.view())};
        forward(w.value(), c, one, state, ws, logits.view());  // first traced step adds the entries
    }
    {
        const std::int32_t one[] = {argmax(logits.view())};
        AllocCounter counter;
        forward(w.value(), c, one, state, ws, logits.view());
        const std::int64_t allocs = counter.allocs();
        EXPECT_EQ(allocs, 0) << "traced decode step allocated";
    }
    trace().enable(false);
    trace().clear();
}

TEST(DecodeAlloc, PackedVerificationMatchesGreedy) {
    const std::string dir = test::model_dir();
    BIBBITY_SKIP_UNLESS_EXISTS(dir + "/config.json");
    auto cfg = load_config(dir);
    ASSERT_TRUE(cfg) << cfg.error();
    auto path = find_checkpoint(dir);
    ASSERT_TRUE(path) << path.error();
    auto st = Safetensors::open(path.value());
    ASSERT_TRUE(st) << st.error();
    auto loaded = load_weights(st.value(), cfg.value(), WeightFormat::W4A8);
    ASSERT_TRUE(loaded) << loaded.error();
    const auto& w = loaded.value();
    const auto& c = cfg.value();
    ASSERT_EQ(w.embed.format(), WeightFormat::W4A8);
    ASSERT_EQ(w.layers.front().delta.in_proj_a.format(), WeightFormat::BF16);
    auto single = make_state(c, 64);
    auto batch = make_state(c, 64);
    auto ws = make_workspace(c, 16, 64);
    Tensor logits({c.vocab}), all({8, c.vocab});
    const std::int32_t prompt[] = {760, 6511, 314};
    prefill(w, c, prompt, single, ws, logits.view());
    prefill(w, c, prompt, batch, ws, logits.view());
    const std::int32_t tokens[] = {20, 13, 709, 123, 987, 10, 11, 12};
    forward_verify(w, c, tokens, batch, ws, all.view());
    for (int i = 0; i < 8; ++i) {
        {
            AllocCounter counter;
            forward(w, c, {tokens + i, 1}, single, ws, logits.view());
            EXPECT_EQ(counter.allocs(), 0);
        }
        ASSERT_TRUE(std::equal(logits.data(), logits.data() + c.vocab, all.data() + i * c.vocab));
    }
    if (w.mtp) {
        SpeculativeDecoder spec(w, c, 64, 1, Rollback::Replay, DraftLength::Fixed, Drafter::Mtp);
        spec.prefill(prompt);
        EXPECT_EQ(spec.generate(24, 248046), generate_greedy(w, c, prompt, 24, 248046));
    }
}

}  // namespace
}  // namespace bibbity
