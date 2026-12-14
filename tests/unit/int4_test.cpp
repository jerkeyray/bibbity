#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <vector>

#include "research/int4.h"
#include "sample/rng.h"

namespace bibbity::research {
namespace {

std::uint16_t bf16(float v) {
    return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(v) >> 16);
}

// Quantize directly from the original inputs. No packed layout, shifts or SIMD.
float reference(const std::uint16_t* row, const float* x, int k) {
    float y = 0;
    for (int g = 0; g < k; g += 64) {
        float wmax = 0, xmax = 0;
        for (int i = g; i < g + 64; ++i) {
            wmax = std::max(wmax, std::abs(bf16_to_float(row[i])));
            xmax = std::max(xmax, std::abs(x[i]));
        }
        const float ws = wmax / 7, xs = xmax / 127;
        if (ws == 0 || xs == 0) continue;
        int dot = 0;
        for (int i = g; i < g + 64; ++i) {
            const int w = static_cast<int>(std::round(bf16_to_float(row[i]) / ws));
            const int a = static_cast<int>(std::nearbyint(x[i] * (1 / xs)));
            dot += w * a;
        }
        y = std::fma(static_cast<float>(dot), ws * xs, y);
    }
    return y;
}

TEST(Int4, PackedMatchesIndependentScalar) {
    Rng rng(19);
    for (const auto [n, k] : {std::pair{4, 64}, {16, 1024}, {1028, 1024}, {1024, 3584}}) {
        std::vector<std::uint16_t> w(n * k);
        std::vector<float> x(k);
        for (auto& v : w) v = bf16(static_cast<float>(rng.uniform() * 2 - 1));
        for (auto& v : x) v = static_cast<float>(rng.uniform() * 6 - 3);
        std::fill_n(w.data(), 64, 0);
        if (k > 64) std::fill_n(x.data() + 64, 64, 0);
        const Int4Matrix packed({w.data(), n, k});
        EXPECT_EQ(packed.bytes(), n * k / 64 * 36);
        std::vector<Int4Matrix::Activation> scratch(k / 64);
        std::vector<float> out(n + 2, 12345);
        packed.matvec(x.data(), out.data() + 1, scratch);
        EXPECT_EQ(out.front(), 12345);
        EXPECT_EQ(out.back(), 12345);
        for (int r = 0; r < n; ++r) {
            ASSERT_EQ(out[r + 1], reference(w.data() + r * k, x.data(), k)) << r;
        }
        std::fill(x.begin(), x.end(), 0);
        packed.matvec(x.data(), out.data() + 1, scratch);
        for (int r = 0; r < n; ++r) ASSERT_EQ(out[r + 1], 0);
    }
}

TEST(Int4, SignedExtremesAndNibbleOrder) {
    std::uint16_t w[4 * 64];
    float x[64];
    for (int i = 0; i < 64; ++i) {
        x[i] = i < 32 ? 127 : -127;
        w[i] = bf16(i < 32 ? 7 : -7);
        w[i + 64] = bf16(i < 32 ? -7 : 7);
        w[i + 128] = bf16(7);
        w[i + 192] = bf16(i == 63 ? -14 : 0);
    }
    const Int4Matrix packed({w, 4, 64});
    std::vector<Int4Matrix::Activation> scratch(1);
    float out[4];
    packed.matvec(x, out, scratch);
    EXPECT_EQ(out[0], 64 * 7 * 127);
    EXPECT_EQ(out[1], -64 * 7 * 127);
    EXPECT_EQ(out[2], 0);
    EXPECT_EQ(out[3], 14 * 127);
}

TEST(Int4, BatchedAndPartialRowsMatchSingleToken) {
    constexpr int k = 128, n = 68;
    Rng rng(12);
    std::vector<std::uint16_t> w(n * k);
    std::vector<float> x(11 * k);
    for (auto& v : w) v = bf16(static_cast<float>(rng.uniform() - 0.5));
    for (auto& v : x) v = static_cast<float>(rng.uniform() - 0.5);
    const auto table = Weight::w4a8({w.data(), n, k});
    ASSERT_EQ(table.format(), WeightFormat::W4A8);
    std::vector<float> full(11 * n);
    for (int t = 0; t < 11; ++t) {
        table.packed().project(x.data() + t * k, full.data() + t * n, 1, 0, n);
    }
    for (const auto [first, count] : {std::pair{0, n}, {0, 17}, {13, 1}, {7, 61}}) {
        std::vector<float> out(11 * count + 2, 12345);
        table.packed().project(x.data(), out.data() + 1, 11, first, count);
        EXPECT_EQ(out.front(), 12345);
        EXPECT_EQ(out.back(), 12345);
        for (int t = 0; t < 11; ++t) {
            for (int r = 0; r < count; ++r) {
                EXPECT_EQ(out[1 + t * count + r], full[t * n + first + r]);
            }
        }
    }
    float row[k];
    table.packed().unpack_row(67, row);
    for (int g = 0; g < k; g += 64) {
        float peak = 0;
        for (int i = g; i < g + 64; ++i) {
            peak = std::max(peak, std::abs(bf16_to_float(w[67 * k + i])));
        }
        const auto scale = peak / 7;
        for (int i = g; i < g + 64; ++i) {
            EXPECT_EQ(row[i], scale * std::round(bf16_to_float(w[67 * k + i]) / scale));
        }
    }
}

// Prefill-length calls take the SMMLA path. Every output must still equal the
// single-token result bit for bit: across 64-token passes, an odd final token,
// a sliced row range, threaded row ranges and a zero activation group.
TEST(Int4, WidePrefillMatchesSingleTokenExactly) {
    constexpr int n = 1028, k = 1024, tokens = 151;
    Rng rng(31);
    std::vector<std::uint16_t> w(n * k);
    std::vector<float> x(tokens * k);
    for (auto& v : w) v = bf16(static_cast<float>(rng.uniform() * 2 - 1));
    for (auto& v : x) v = static_cast<float>(rng.uniform() * 6 - 3);
    std::fill_n(x.data() + 70 * k + 128, 64, 0.0f);
    const Int4Matrix packed({w.data(), n, k}, Int4Scale::Fitted);
    std::vector<float> single(tokens * n);
    for (int t = 0; t < tokens; ++t) {
        packed.project(x.data() + t * k, single.data() + t * n, 1, 0, n);
    }
    for (const auto [first, count] : {std::pair{0, n}, {5, 1001}}) {
        std::vector<float> out(tokens * count + 2, 12345);
        packed.project(x.data(), out.data() + 1, tokens, first, count);
        EXPECT_EQ(out.front(), 12345);
        EXPECT_EQ(out.back(), 12345);
        for (int t = 0; t < tokens; ++t) {
            for (int r = 0; r < count; ++r) {
                ASSERT_EQ(out[1 + t * count + r], single[t * n + first + r]) << t << ' ' << r;
            }
        }
    }
}

TEST(Int4, FittedScalePreservesLayoutAndReducesWeightError) {
    constexpr int n = 8, k = 128;
    Rng rng(77);
    std::uint16_t w[n * k]{};
    for (int j = k; j < n * k; ++j) w[j] = bf16(static_cast<float>(rng.uniform() * 2 - 1));
    const Int4Matrix peak({w, n, k});
    const Int4Matrix fit({w, n, k}, Int4Scale::Fitted);
    EXPECT_EQ(peak.bytes(), fit.bytes());
    float x[k];
    for (int j = 0; j < k; ++j) x[j] = j % 2 ? -127 : 127;
    float y[n];
    fit.project(x, y, 1, 0, n);
    for (int r = 0; r < n; ++r) {
        float a[k], b[k];
        peak.unpack_row(r, a);
        fit.unpack_row(r, b);
        double ref = 0, err_a = 0, err_b = 0;
        for (int j = 0; j < k; ++j) {
            const double v = bf16_to_float(w[r * k + j]);
            ref += static_cast<double>(x[j]) * b[j];
            err_a += (v - a[j]) * (v - a[j]);
            err_b += (v - b[j]) * (v - b[j]);
        }
        EXPECT_LE(err_b, err_a + 1e-6);
        EXPECT_NEAR(y[r], ref, 0.001);
    }
}

TEST(Int4DeathTest, RejectsIncompleteTilesAndShortScratch) {
    const std::uint16_t w[256]{};
    EXPECT_DEATH((Int4Matrix{Bf16Matrix{w, 3, 64}}), "complete");
    EXPECT_DEATH((Int4Matrix{Bf16Matrix{w, 4, 63}}), "complete");
    const Int4Matrix packed({w, 4, 64});
    std::vector<Int4Matrix::Activation> scratch;
    EXPECT_DEATH(packed.matvec(nullptr, nullptr, scratch), "scratch");
}

}  // namespace
}  // namespace bibbity::research
