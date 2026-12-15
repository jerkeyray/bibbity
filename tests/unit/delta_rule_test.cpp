#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

#include "layers/delta_rule.h"

namespace bibbity::layers {
namespace {

// Scalar oracle with separate multiplies and adds.
void scalar_step(std::vector<float>& state, const std::vector<float>& k,
                 const std::vector<float>& v, float decay, float beta,
                 const std::vector<float>& q, std::vector<float>& out) {
#pragma clang fp contract(off)
    std::vector<float> recall(v.size());
    std::fill(out.begin(), out.end(), 0.0f);
    for (std::size_t i = 0; i < k.size(); ++i) {
        for (std::size_t j = 0; j < v.size(); ++j) {
            float& s = state[i * v.size() + j];
            s *= decay;
            recall[j] += s * k[i];
        }
    }
    for (std::size_t j = 0; j < v.size(); ++j) {
        const float delta = (v[j] - recall[j]) * beta;
        for (std::size_t i = 0; i < k.size(); ++i) {
            float& s = state[i * v.size() + j];
            s += k[i] * delta;
            out[j] += s * q[i];
        }
    }
}

void expect_close(const std::vector<float>& got, const std::vector<float>& want) {
    float peak = 0.0f;
    for (float x : want) peak = std::max(peak, std::abs(x));
    for (std::size_t i = 0; i < want.size(); ++i) {
        EXPECT_NEAR(got[i], want[i], 1e-6f * peak) << "element " << i;
    }
}

TEST(DeltaRule, MatchesScalarReference) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> sample(-1.0f, 1.0f);
    std::uniform_real_distribution<float> gate(0.1f, 0.95f);
    for (auto [Dk, Dv] : {std::pair{128, 128}, {5, 7}, {1, 3}}) {
        SCOPED_TRACE(::testing::Message() << "Dk=" << Dk << " Dv=" << Dv);
        std::vector<float> state(static_cast<std::size_t>(Dk * Dv));
        for (float& x : state) x = sample(rng);
        auto scalar = state;
        auto replayed = state;
        std::vector<float> k(static_cast<std::size_t>(Dk)), q(k.size());
        std::vector<float> v(static_cast<std::size_t>(Dv)), out(v.size()), want(v.size());
        std::vector<float> recall(v.size());
        const float scale = 1.0f / std::sqrt(static_cast<float>(Dk));
        for (int t = 0; t < 4; ++t) {
            SCOPED_TRACE(t);
            for (float& x : k) x = sample(rng) * scale;
            for (float& x : q) x = sample(rng) * scale;
            for (float& x : v) x = sample(rng);
            const float decay = gate(rng);
            const float beta = gate(rng);
            scalar_step(scalar, k, v, decay, beta, q, want);
            delta_rule_step(state.data(), k.data(), v.data(), decay, beta, q.data(),
                            out.data(), recall.data(), Dk, Dv);
            delta_rule_step(replayed.data(), k.data(), v.data(), decay, beta, nullptr,
                            nullptr, recall.data(), Dk, Dv);
            expect_close(state, scalar);
            expect_close(out, want);
            EXPECT_EQ(std::memcmp(state.data(), replayed.data(), state.size() * sizeof(float)), 0);
        }
    }
}

// Undoing steps newest first returns to the starting state up to rounding. Each undo scales
// error by 1/decay, and by 1/(decay (1 - beta)) along the unit key, so Dk = 1 (where the key
// is the whole state) is left out: seven tokens can amplify rounding by 33^7 there.
TEST(DeltaRule, UndoInvertsSteps) {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> sample(-1.0f, 1.0f);
    std::uniform_real_distribution<float> gate(0.3f, 0.9f);
    for (auto [Dk, Dv] : {std::pair{128, 128}, {5, 7}}) {
        SCOPED_TRACE(::testing::Message() << "Dk=" << Dk << " Dv=" << Dv);
        constexpr int kTokens = 7;
        std::vector<float> start(static_cast<std::size_t>(Dk * Dv));
        for (float& x : start) x = sample(rng);
        auto state = start;
        std::vector<std::vector<float>> ks(kTokens), vs(kTokens);
        std::vector<float> decays(kTokens), betas(kTokens), scratch(static_cast<std::size_t>(Dv));
        for (int t = 0; t < kTokens; ++t) {
            auto& k = ks[t];
            k.resize(static_cast<std::size_t>(Dk));
            double norm = 0;
            for (float& x : k) {
                x = sample(rng);
                norm += static_cast<double>(x) * x;
            }
            for (float& x : k) x = static_cast<float>(x / std::sqrt(norm));
            vs[t].resize(static_cast<std::size_t>(Dv));
            for (float& x : vs[t]) x = sample(rng);
            decays[t] = gate(rng);
            betas[t] = gate(rng);
            delta_rule_step(state.data(), k.data(), vs[t].data(), decays[t], betas[t], nullptr,
                            nullptr, scratch.data(), Dk, Dv);
        }
        for (int t = kTokens - 1; t >= 0; --t) {
            delta_rule_undo(state.data(), ks[t].data(), vs[t].data(), decays[t], betas[t],
                            scratch.data(), Dk, Dv);
        }
        double err = 0, ref = 0;
        for (std::size_t i = 0; i < start.size(); ++i) {
            err += (state[i] - start[i]) * static_cast<double>(state[i] - start[i]);
            ref += static_cast<double>(start[i]) * start[i];
        }
        EXPECT_LT(std::sqrt(err / ref), 1e-4);
    }
}

// One step with a key shorter than unit length exercises the kᵀk term of the inverse.
TEST(DeltaRule, UndoUsesKeyNorm) {
    std::vector<float> state = {0.7f, -0.2f, 1.3f};
    const auto start = state;
    const std::vector<float> k = {0.5f}, v = {0.4f, -1.1f, 0.9f};
    std::vector<float> scratch(3);
    delta_rule_step(state.data(), k.data(), v.data(), 0.8f, 0.6f, nullptr, nullptr,
                    scratch.data(), 1, 3);
    delta_rule_undo(state.data(), k.data(), v.data(), 0.8f, 0.6f, scratch.data(), 1, 3);
    for (std::size_t i = 0; i < start.size(); ++i) EXPECT_NEAR(state[i], start[i], 1e-6f);
}

}  // namespace
}  // namespace bibbity::layers
