// matmul_small against one-token GEMVs: row t of the small-batch result must be bit-identical
// to matvec_fast / matvec_bf16 of x[t]. That's what lets speculative decoding verify k guessed
// tokens and get exactly the logits k decode steps would give.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include "ops/ops.h"
#include "runtime/tensor.h"
#include "runtime/weight.h"
#include "sample/rng.h"

namespace bibbity {
namespace {

Tensor random_floats(std::int64_t rows, std::int64_t cols, Rng& rng) {
    Tensor t({rows, cols});
    for (std::int64_t i = 0; i < t.numel(); ++i) {
        t.data()[i] = static_cast<float>(rng.uniform() * 2.0 - 1.0);
    }
    return t;
}

bool same_bits(const float* a, const float* b, std::int64_t n, std::int64_t* at) {
    for (std::int64_t i = 0; i < n; ++i) {
        if (std::memcmp(a + i, b + i, sizeof(float)) != 0) {
            *at = i;
            return false;
        }
    }
    return true;
}

struct Shape {
    std::int64_t n;
    std::int64_t k;
};

// Tails in K, few and many rows (the latter split over the thread pool), model shapes.
const Shape kShapes[] = {{1, 1},      {3, 5},      {7, 33},      {17, 255},  {4099, 1024},
                         {3584, 1024}, {1024, 3584}, {6144, 1024}, {16, 1024}};

TEST(OpsSmall, Fp32RowsEqualOneTokenGemv) {
    Rng rng(21);
    for (const Shape s : kShapes) {
        const Tensor w = random_floats(s.n, s.k, rng);
        for (std::int64_t m = 1; m <= ops::kSmallBatchMax; ++m) {
            SCOPED_TRACE(::testing::Message() << "n " << s.n << ", k " << s.k << ", m " << m);
            const Tensor x = random_floats(m, s.k, rng);
            Tensor got({m, s.n});
            ops::matmul_small(x.view(), w.view(), got.view());
            Tensor want({s.n});
            for (std::int64_t t = 0; t < m; ++t) {
                ops::matvec_fast(w.view(), x.view().row(t), want.view());
                std::int64_t at = 0;
                ASSERT_TRUE(same_bits(got.data() + t * s.n, want.data(), s.n, &at))
                    << "token " << t << ", row " << at;
            }
        }
    }
}

TEST(OpsSmall, Bf16RowsEqualOneTokenGemv) {
    Rng rng(22);
    for (const Shape s : kShapes) {
        std::vector<std::uint16_t> w(static_cast<std::size_t>(s.n * s.k));
        // bf16 values in about [0.008, 0.03]
        for (auto& h : w) h = static_cast<std::uint16_t>(0x3C00 + rng.next() % 0x0400);
        const Bf16Matrix bw{w.data(), s.n, s.k};
        for (std::int64_t m : {2, 5, 8}) {
            SCOPED_TRACE(::testing::Message() << "n " << s.n << ", k " << s.k << ", m " << m);
            const Tensor x = random_floats(m, s.k, rng);
            Tensor got({m, s.n});
            ops::matmul_small_bf16(x.view(), bw, got.view());
            Tensor want({s.n});
            for (std::int64_t t = 0; t < m; ++t) {
                ops::matvec_bf16(bw, x.view().row(t), want.view());
                std::int64_t at = 0;
                ASSERT_TRUE(same_bits(got.data() + t * s.n, want.data(), s.n, &at))
                    << "token " << t << ", row " << at;
            }
        }
    }
}

// linear() uses matmul_small only inside a SmallBatchScope, and only up to kSmallBatchMax.
TEST(OpsSmall, LinearUsesItOnlyInsideTheScope) {
    Rng rng(23);
    const Tensor w = random_floats(300, 200, rng);
    const Tensor x = random_floats(4, 200, rng);
    Tensor small({4, 300});
    ops::matmul_small(x.view(), w.view(), small.view());
    Tensor gemm({4, 300});
    ops::matmul_fast(x.view(), w.view(), gemm.view());
    Tensor got({4, 300});
    ops::linear(x.view(), w.view(), got.view());
    std::int64_t at = 0;
    EXPECT_TRUE(same_bits(got.data(), gemm.data(), got.numel(), &at)) << "outside: the GEMM";
    {
        const ops::SmallBatchScope scope;
        ops::linear(x.view(), w.view(), got.view());
        EXPECT_TRUE(same_bits(got.data(), small.data(), got.numel(), &at)) << "inside: small";
    }
    ops::linear(x.view(), w.view(), got.view());
    EXPECT_TRUE(same_bits(got.data(), gemm.data(), got.numel(), &at)) << "after: the GEMM again";
}

}  // namespace
}  // namespace bibbity
