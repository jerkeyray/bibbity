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

}  // namespace
}  // namespace bibbity::layers
