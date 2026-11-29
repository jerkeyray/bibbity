// PR-3: a decode step makes zero heap allocations. Everything it needs was allocated once
// up front: the weights, the ModelState (caches, DeltaNet state), the Workspace (arena,
// positions buffer) and the logits. Counted with the replaced operator new (see
// src/counting/), so any hidden allocation, a std::string, a vector growing, a temporary
// Tensor, fails this test.

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>

#include "counting/alloc_counter.h"
#include "loader/config.h"
#include "loader/safetensors.h"
#include "model/forward.h"
#include "model/weights.h"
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

}  // namespace
}  // namespace bibbity
