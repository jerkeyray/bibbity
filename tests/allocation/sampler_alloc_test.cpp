// The sampler runs once per decode step, so it must not allocate either (PR-3): every
// buffer is sized to the vocab in the constructor.

#include <gtest/gtest.h>

#include <cstdint>

#include "counting/alloc_counter.h"
#include "runtime/tensor.h"
#include "sample/sampler.h"

namespace bibbity {
namespace {

using test::AllocCounter;

TEST(SamplerAlloc, SampleAllocatesNothing) {
    constexpr std::int64_t kVocab = 248320;
    Tensor logits({kVocab});
    for (std::int64_t i = 0; i < kVocab; ++i) {
        logits.data()[i] = static_cast<float>((i * 7919) % 1000) * 0.01f;
    }
    SamplingParams full;  // top-p without top-k: the full-sort path
    full.temperature = 0.8f;
    full.top_p = 0.9f;
    const SamplingParams configs[] = {SamplingParams{}, qwen_recommended(1), full};
    for (const SamplingParams& p : configs) {
        Sampler s(kVocab, p);
        s.observe(3);
        AllocCounter counter;
        for (int i = 0; i < 3; ++i) s.sample(logits.view());
        const std::int64_t allocs = counter.allocs();
        EXPECT_EQ(allocs, 0) << "temperature " << p.temperature << " top_k " << p.top_k
                             << " top_p " << p.top_p;
    }
}

}  // namespace
}  // namespace bibbity
