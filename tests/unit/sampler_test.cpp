#include "sample/sampler.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "sample/rng.h"

namespace bibbity {
namespace {

// ---- Rng ----

// Pinned against an independent Python implementation of splitmix64 + xoshiro256**. If
// these change, every seeded run in the project changes with them.
TEST(Rng, MatchesReferenceStream) {
    Rng a(0);
    EXPECT_EQ(a.next(), 0x99ec5f36cb75f2b4ULL);
    EXPECT_EQ(a.next(), 0xbf6e1f784956452aULL);
    EXPECT_EQ(a.next(), 0x1a5f849d4933e6e0ULL);
    Rng b(42);
    EXPECT_EQ(b.next(), 0x15780b2e0c2ec716ULL);
    EXPECT_EQ(b.next(), 0x6104d9866d113a7eULL);
    EXPECT_EQ(b.next(), 0xae17533239e499a1ULL);
}

TEST(Rng, UniformIsInUnitIntervalWithMeanHalf) {
    Rng r(7);
    double sum = 0.0;
    constexpr int kN = 100000;
    for (int i = 0; i < kN; ++i) {
        const double u = r.uniform();
        ASSERT_GE(u, 0.0);
        ASSERT_LT(u, 1.0);
        sum += u;
    }
    EXPECT_NEAR(sum / kN, 0.5, 0.005);  // std error ~0.0009
}

// ---- Sampler ----

Tensor make_logits(const std::vector<float>& v) {
    Tensor t({static_cast<std::int64_t>(v.size())});
    for (std::size_t i = 0; i < v.size(); ++i) t.data()[i] = v[i];
    return t;
}

// Frequencies of each token over n draws.
std::vector<double> frequencies(Sampler& s, ConstTensorView logits, int n) {
    std::vector<double> f(static_cast<std::size_t>(logits.numel()), 0.0);
    for (int i = 0; i < n; ++i) f[static_cast<std::size_t>(s.sample(logits))] += 1.0;
    for (double& x : f) x /= n;
    return f;
}

TEST(Sampler, TemperatureZeroIsArgmaxFirstOnTies) {
    Tensor l = make_logits({1.0f, 3.0f, 2.0f, 3.0f});
    Sampler s(4, SamplingParams{});
    for (int i = 0; i < 10; ++i) EXPECT_EQ(s.sample(l.view()), 1);
}

TEST(Sampler, MatchesSoftmaxAtTemperatureOne) {
    Tensor l = make_logits({std::log(0.5f), std::log(0.3f), std::log(0.2f)});
    SamplingParams p;
    p.temperature = 1.0f;
    p.seed = 1;
    Sampler s(3, p);
    const std::vector<double> f = frequencies(s, l.view(), 200000);
    EXPECT_NEAR(f[0], 0.5, 0.005);
    EXPECT_NEAR(f[1], 0.3, 0.005);
    EXPECT_NEAR(f[2], 0.2, 0.005);
}

TEST(Sampler, LowTemperatureSharpens) {
    // T = 0.5 squares the probabilities: 0.25, 0.09, 0.04, normalized by 0.38.
    Tensor l = make_logits({std::log(0.5f), std::log(0.3f), std::log(0.2f)});
    SamplingParams p;
    p.temperature = 0.5f;
    p.seed = 2;
    Sampler s(3, p);
    const std::vector<double> f = frequencies(s, l.view(), 200000);
    EXPECT_NEAR(f[0], 0.25 / 0.38, 0.005);
    EXPECT_NEAR(f[1], 0.09 / 0.38, 0.005);
    EXPECT_NEAR(f[2], 0.04 / 0.38, 0.005);
}

TEST(Sampler, TopKKeepsOnlyTheKLargest) {
    Tensor l = make_logits({0.0f, 5.0f, 1.0f, 4.0f, 2.0f});
    SamplingParams p;
    p.temperature = 100.0f;  // nearly uniform: every token would show up without top-k
    p.top_k = 2;
    p.seed = 3;
    Sampler s(5, p);
    const std::vector<double> f = frequencies(s, l.view(), 20000);
    EXPECT_EQ(f[0] + f[2] + f[4], 0.0);
    EXPECT_NEAR(f[1], 0.5, 0.02);
    EXPECT_NEAR(f[3], 0.5, 0.02);
}

TEST(Sampler, TopKBreaksTiesByLowestId) {
    Tensor l = make_logits({1.0f, 2.0f, 2.0f, 2.0f});
    SamplingParams p;
    p.temperature = 1.0f;
    p.top_k = 1;
    Sampler s(4, p);
    for (int i = 0; i < 10; ++i) EXPECT_EQ(s.sample(l.view()), 1);
}

TEST(Sampler, TopPKeepsTheSmallestPrefix) {
    // 0.5 + 0.3 = 0.8 >= 0.75: tokens 0 and 1 stay, renormalized to 0.625 / 0.375.
    Tensor l = make_logits({std::log(0.5f), std::log(0.3f), std::log(0.2f)});
    SamplingParams p;
    p.temperature = 1.0f;
    p.top_p = 0.75f;
    p.seed = 4;
    Sampler s(3, p);
    const std::vector<double> f = frequencies(s, l.view(), 200000);
    EXPECT_EQ(f[2], 0.0);
    EXPECT_NEAR(f[0], 0.625, 0.005);
    EXPECT_NEAR(f[1], 0.375, 0.005);
}

TEST(Sampler, TinyTopPIsGreedy) {
    Tensor l = make_logits({0.1f, 0.3f, 0.2f});
    SamplingParams p;
    p.temperature = 1.0f;
    p.top_p = 1e-6f;
    Sampler s(3, p);
    for (int i = 0; i < 100; ++i) EXPECT_EQ(s.sample(l.view()), 1);
}

TEST(Sampler, PresencePenaltyAppliesOnlyToObservedTokens) {
    // Token 0 leads by 1. After it's observed, a penalty of 2 puts it 1 behind token 1.
    Tensor l = make_logits({1.0f, 0.0f, -5.0f});
    SamplingParams p;
    p.presence_penalty = 2.0f;  // greedy: the penalty alone decides
    Sampler s(3, p);
    EXPECT_EQ(s.sample(l.view()), 0);
    s.observe(0);
    EXPECT_EQ(s.sample(l.view()), 1);
    s.observe(0);  // seen twice still costs only once
    EXPECT_EQ(s.sample(l.view()), 1);
}

TEST(Sampler, SameSeedSameSequenceDifferentSeedDifferent) {
    Tensor l = make_logits(std::vector<float>(1000, 0.0f));  // uniform over 1000 tokens
    auto run = [&](std::uint64_t seed) {
        SamplingParams p;
        p.temperature = 1.0f;
        p.top_p = 0.9f;  // exercises the sorted path
        p.seed = seed;
        Sampler s(1000, p);
        std::vector<std::int32_t> out;
        for (int i = 0; i < 50; ++i) out.push_back(s.sample(l.view()));
        return out;
    };
    EXPECT_EQ(run(11), run(11));
    EXPECT_NE(run(11), run(12));
}

TEST(Sampler, ResetClearsPresencePenaltyHistory) {
    Tensor logits = make_logits({1.0f, 0.0f});
    SamplingParams p;
    p.presence_penalty = 2.0f;
    Sampler s(2, p);
    s.observe(0);
    ASSERT_EQ(s.sample(logits.view()), 1);

    s.reset();
    Sampler fresh(2, p);
    EXPECT_EQ(s.sample(logits.view()), fresh.sample(logits.view()));
}

TEST(Sampler, ResetRestartsTheSeededStream) {
    Tensor logits = make_logits({0.0f, 0.0f, 0.0f, 0.0f});
    SamplingParams p;
    p.temperature = 1.0f;
    p.seed = 42;
    Sampler s(4, p);
    s.sample(logits.view());

    s.reset();
    Sampler fresh(4, p);
    for (int i = 0; i < 8; ++i) {
        ASSERT_EQ(s.sample(logits.view()), fresh.sample(logits.view())) << "draw " << i;
    }
}

TEST(Sampler, MaskedLogitsAreNeverSampled) {
    const float ninf = -std::numeric_limits<float>::infinity();
    Tensor l = make_logits({ninf, 0.0f, ninf, 0.0f});
    SamplingParams p;
    p.temperature = 1.0f;
    p.seed = 5;
    Sampler s(4, p);
    const std::vector<double> f = frequencies(s, l.view(), 10000);
    EXPECT_EQ(f[0] + f[2], 0.0);
}

TEST(SamplerDeathTest, RejectsBadParams) {
    SamplingParams p;
    p.top_p = 0.0f;
    EXPECT_DEATH(Sampler(4, p), "top_p");
    SamplingParams q;
    q.temperature = -1.0f;
    EXPECT_DEATH(Sampler(4, q), "temperature");
}

TEST(SamplerDeathTest, RejectsNaN) {
    Tensor l = make_logits({0.0f, std::nanf("")});
    Sampler s(2, SamplingParams{});
    EXPECT_DEATH(s.sample(l.view()), "NaN");
}

}  // namespace
}  // namespace bibbity
