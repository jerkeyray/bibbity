// bf16 kernels against the fp32 kernels on the same weights, widened.
//
// bf16 → fp32 is exact, and the bf16 kernels keep the fp32 kernels' summation order, so the
// results must be equal bit for bit, on random data, not just within a tolerance. Any
// difference means a lane got shuffled (vshll low/high swapped), a tail element was widened
// wrong, or a block boundary in matmul_bf16 split a row.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include "ops/ops.h"
#include "runtime/tensor.h"
#include "runtime/weight.h"
#include "sample/rng.h"
#include "sched/thread_pool.h"

namespace bibbity {
namespace {

// Random bf16 weights (any finite value: random sign, exponent near 1, random mantissa),
// plus the same weights widened to fp32.
struct Weights {
    std::vector<std::uint16_t> bf16;
    Tensor f32;

    Weights(std::int64_t n, std::int64_t k, Rng& rng)
        : bf16(static_cast<std::size_t>(n * k)), f32({n, k}) {
        for (std::int64_t i = 0; i < n * k; ++i) {
            const auto r = rng.next();
            // sign | exponent 120..127 (values ~2^-7 .. 1) | 7 random mantissa bits
            const auto h = static_cast<std::uint16_t>(
                ((r & 1) << 15) | ((120 + (r >> 1) % 8) << 7) | ((r >> 8) & 0x7F));
            bf16[static_cast<std::size_t>(i)] = h;
            f32.data()[i] = bf16_to_float(h);
        }
    }
    Bf16Matrix view(std::int64_t n, std::int64_t k) const { return {bf16.data(), n, k}; }
};

Tensor random_floats(std::initializer_list<std::int64_t> shape, Rng& rng) {
    Tensor t(shape);
    for (std::int64_t i = 0; i < t.numel(); ++i) {
        t.data()[i] = static_cast<float>(rng.uniform() * 2.0 - 1.0);
    }
    return t;
}

bool bit_equal(const float* a, const float* b, std::int64_t n, std::int64_t* where) {
    for (std::int64_t i = 0; i < n; ++i) {
        if (std::memcmp(a + i, b + i, sizeof(float)) != 0) {
            *where = i;
            return false;
        }
    }
    return true;
}

struct Shape {
    std::int64_t n;
    std::int64_t k;
};

const Shape kShapes[] = {
    {1, 1},     {3, 5},      {5, 17},     {13, 33},    {31, 255},   {17, 1023},
    {4099, 1024}, {3584, 1024}, {1024, 3584}, {6144, 1024}, {16, 1024}, {1024, 2048},
};

TEST(OpsBf16, ParallelMatvecMatchesSerialAcrossSplitBoundary) {
    const int original = sched::pool().size();
    Rng rng(57);
    for (const Shape s : {Shape{959, 257}, Shape{961, 257}, Shape{3585, 1023}}) {
        const Weights w(s.n, s.k, rng);
        const Tensor x = random_floats({s.k}, rng);
        Tensor want({s.n});
        Tensor got({s.n});
        sched::set_threads(1);
        ops::matvec_fast(w.f32.view(), x.view(), want.view());
        sched::set_threads(4);
        std::int64_t at = 0;
        ops::matvec_fast(w.f32.view(), x.view(), got.view());
        EXPECT_TRUE(bit_equal(got.data(), want.data(), s.n, &at)) << "fp32 row " << at;
        got = Tensor({s.n});
        ops::matvec_bf16(w.view(s.n, s.k), x.view(), got.view());
        EXPECT_TRUE(bit_equal(got.data(), want.data(), s.n, &at)) << "bf16 row " << at;
    }
    sched::set_threads(original);
}

TEST(OpsBf16, MatvecEqualsFp32BitForBit) {
    Rng rng(11);
    for (const Shape s : kShapes) {
        SCOPED_TRACE(::testing::Message() << "n " << s.n << ", k " << s.k);
        const Weights w(s.n, s.k, rng);
        const Tensor x = random_floats({s.k}, rng);
        Tensor want({s.n});
        Tensor got({s.n});
        ops::matvec_fast(w.f32.view(), x.view(), want.view());
        ops::matvec_bf16(w.view(s.n, s.k), x.view(), got.view());
        std::int64_t at = 0;
        ASSERT_TRUE(bit_equal(got.data(), want.data(), s.n, &at)) << "row " << at;
    }
}

// x starting at an odd float offset, as when it's a row of a bigger tensor.
TEST(OpsBf16, MatvecUnalignedX) {
    Rng rng(12);
    const Weights w(37, 100, rng);
    const Tensor xbuf = random_floats({101}, rng);
    const ConstTensorView x = xbuf.view().slice(1, 101);
    Tensor want({37});
    Tensor got({37});
    ops::matvec_fast(w.f32.view(), x, want.view());
    ops::matvec_bf16(w.view(37, 100), x, got.view());
    std::int64_t at = 0;
    ASSERT_TRUE(bit_equal(got.data(), want.data(), 37, &at)) << "row " << at;
}

TEST(OpsBf16, MatmulEqualsFp32BitForBit) {
    Rng rng(13);
    // m tokens x shapes, including n above the scratch block (2^20 / k rows) so blocking runs.
    const struct {
        std::int64_t m, n, k;
    } cases[] = {{2, 3, 5}, {7, 31, 255}, {24, 3584, 1024}, {9, 1024, 3584}, {5, 6144, 1024},
                 {33, 16, 1024}, {3, 4099, 1024}};
    for (const auto c : cases) {
        SCOPED_TRACE(::testing::Message() << "m " << c.m << ", n " << c.n << ", k " << c.k);
        const Weights w(c.n, c.k, rng);
        const Tensor x = random_floats({c.m, c.k}, rng);
        Tensor want({c.m, c.n});
        Tensor got({c.m, c.n});
        ops::matmul_fast(x.view(), w.f32.view(), want.view());
        ops::matmul_bf16(x.view(), w.view(c.n, c.k), got.view());
        std::int64_t at = 0;
        ASSERT_TRUE(bit_equal(got.data(), want.data(), c.m * c.n, &at))
            << "row " << at / c.n << " col " << at % c.n;
    }
}

TEST(OpsBf16, SingletonGemmMatchesBatchedModelProjectionsInBothFormats) {
    Rng rng(16);
    const Shape projections[] = {{16, 1024},   {512, 1024},  {1024, 2048}, {1024, 3584},
                                 {2048, 1024}, {3584, 1024}, {4096, 1024}, {6144, 1024}};
    for (const Shape s : projections) {
        SCOPED_TRACE(::testing::Message() << "n " << s.n << ", k " << s.k);
        const Weights w(s.n, s.k, rng);
        Tensor f32({1, s.n});
        Tensor bf16({1, s.n});
        for (const std::int64_t m : {2, 5, 256}) {
            SCOPED_TRACE(::testing::Message() << "m " << m);
            const Tensor x = random_floats({m, s.k}, rng);
            Tensor batch({m, s.n});
            ops::matmul_fast(x.view(), w.f32.view(), batch.view());
            for (const std::int64_t t : {std::int64_t{0}, m / 2, m - 1}) {
                const auto row = x.view().slice(t, t + 1);
                ops::matmul_fast(row, w.f32.view(), f32.view());
                ops::matmul_bf16(row, w.view(s.n, s.k), bf16.view());
                std::int64_t at = 0;
                const float* want = batch.view().row(t).data();
                ASSERT_TRUE(bit_equal(f32.data(), want, s.n, &at))
                    << "fp32: row " << t << ", " << at;
                ASSERT_TRUE(bit_equal(bf16.data(), want, s.n, &at))
                    << "bf16: row " << t << ", " << at;
            }
        }
    }
}

TEST(OpsBf16, LinearAndEmbeddingDispatch) {
    Rng rng(14);
    const Weights w(40, 64, rng);
    const Weight bf = Weight::bf16(w.bf16.data(), 40, 64);
    Tensor f32copy({40, 64});
    std::memcpy(f32copy.data(), w.f32.data(), 40 * 64 * sizeof(float));
    const Weight f = Weight::f32(std::move(f32copy));
    EXPECT_EQ(bf.bytes(), 40 * 64 * 2);
    EXPECT_EQ(f.bytes(), 40 * 64 * 4);

    for (std::int64_t t : {1, 3}) {
        const Tensor x = random_floats({t, 64}, rng);
        Tensor a({t, 40});
        Tensor b({t, 40});
        ops::linear(x.view(), bf, a.view());
        ops::linear(x.view(), f, b.view());
        std::int64_t at = 0;
        ASSERT_TRUE(bit_equal(a.data(), b.data(), t * 40, &at)) << "T " << t << " at " << at;
    }

    const std::int32_t ids[] = {0, 39, 7, 7};
    Tensor a({4, 64});
    Tensor b({4, 64});
    ops::embedding(bf, ids, a.view());
    ops::embedding(f, ids, b.view());
    std::int64_t at = 0;
    ASSERT_TRUE(bit_equal(a.data(), b.data(), 4 * 64, &at)) << "at " << at;
}

}  // namespace
}  // namespace bibbity
