#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>

#include "op_fixtures.h"
#include "op_test_util.h"
#include "ops/ops.h"

namespace bibbity {
namespace {

namespace fx = fixtures;
using test::all_close;
using test::from_array;

// Float32 sums over a short row, a sqrt or exp, and a divide: a few ulps. rtol 1e-6 is
// about 8 ulps; atol covers outputs near zero.
constexpr float kAtol = 1e-6f;
constexpr float kRtol = 1e-6f;

TEST(OpsRowwise, SoftmaxMatchesNumpy) {
    const Tensor x = from_array(fx::softmax::x, {fx::softmax::rows, fx::softmax::dim});
    Tensor out({fx::softmax::rows, fx::softmax::dim});
    ops::softmax(x.view(), out.view());
    EXPECT_TRUE(all_close(out.view(), fx::softmax::out, kAtol, kRtol));
}

// Row 2 of the fixture is ~1000: exp(1000) overflows float32. Max-subtraction keeps it
// finite. Each row must also sum to 1.
TEST(OpsRowwise, SoftmaxRowsAreFiniteAndSumToOne) {
    const Tensor x = from_array(fx::softmax::x, {fx::softmax::rows, fx::softmax::dim});
    Tensor out({fx::softmax::rows, fx::softmax::dim});
    ops::softmax(x.view(), out.view());
    for (std::int64_t r = 0; r < fx::softmax::rows; ++r) {
        double sum = 0.0;
        for (std::int64_t i = 0; i < fx::softmax::dim; ++i) {
            const float p = out.data()[r * fx::softmax::dim + i];
            ASSERT_TRUE(std::isfinite(p)) << "row " << r;
            sum += p;
        }
        EXPECT_NEAR(sum, 1.0, 1e-6) << "row " << r;
    }
    // Row 3 is constant, so every probability is exactly 1/9 within rounding.
    EXPECT_NEAR(out.data()[3 * fx::softmax::dim], 1.0f / 9.0f, 1e-7f);
}

TEST(OpsRowwise, SoftmaxInPlace) {
    Tensor x = from_array(fx::softmax::x, {fx::softmax::rows, fx::softmax::dim});
    ops::softmax(x.view(), x.view());
    EXPECT_TRUE(all_close(x.view(), fx::softmax::out, kAtol, kRtol));
}

TEST(OpsRowwise, RmsNorm1pMatchesNumpy) {
    namespace c = fx::rmsnorm_1p;
    const Tensor x = from_array(c::x, {c::rows, c::dim});
    const Tensor w = from_array(c::w, {c::dim});
    Tensor out({c::rows, c::dim});
    ops::rmsnorm_1p(x.view(), w.view(), static_cast<float>(c::eps), out.view());
    EXPECT_TRUE(all_close(out.view(), c::out, kAtol, kRtol));
}

TEST(OpsRowwise, RmsNormPlainWeightMatchesNumpy) {
    namespace c = fx::rmsnorm;
    const Tensor x = from_array(c::x, {c::rows, c::dim});
    const Tensor w = from_array(c::w, {c::dim});
    Tensor out({c::rows, c::dim});
    ops::rmsnorm(x.view(), w.view(), static_cast<float>(c::eps), out.view());
    EXPECT_TRUE(all_close(out.view(), c::out, kAtol, kRtol));
}

// The two norms differ only in the weight: rmsnorm_1p with w = 0 must equal rmsnorm with
// w = 1, bit for bit (0 + 1 and 1 + 0 are both exactly 1).
TEST(OpsRowwise, RmsNorm1pWithZeroWeightIsPlainWithOnes) {
    namespace c = fx::rmsnorm_1p;
    const Tensor x = from_array(c::x, {c::rows, c::dim});
    const Tensor zeros = Tensor::zeros({c::dim});
    Tensor ones({c::dim});
    for (std::int64_t i = 0; i < c::dim; ++i) {
        ones.data()[i] = 1.0f;
    }
    Tensor a({c::rows, c::dim});
    Tensor b({c::rows, c::dim});
    ops::rmsnorm_1p(x.view(), zeros.view(), 1e-6f, a.view());
    ops::rmsnorm(x.view(), ones.view(), 1e-6f, b.view());
    for (std::int64_t i = 0; i < a.numel(); ++i) {
        EXPECT_EQ(a.data()[i], b.data()[i]);
    }
}

TEST(OpsRowwise, L2NormMatchesNumpy) {
    namespace c = fx::l2norm;
    const Tensor x = from_array(c::x, {c::rows, c::dim});
    Tensor out({c::rows, c::dim});
    ops::l2norm(x.view(), static_cast<float>(c::eps), out.view());
    EXPECT_TRUE(all_close(out.view(), c::out, kAtol, kRtol));
}

// Rank-3 input is just more rows: [3, 16] and [3, 1, 16] give the same answer.
TEST(OpsRowwise, ExtraDimsAreRows) {
    namespace c = fx::l2norm;
    const Tensor x = from_array(c::x, {c::rows, 1, c::dim});
    Tensor out({c::rows, 1, c::dim});
    ops::l2norm(x.view(), static_cast<float>(c::eps), out.view());
    EXPECT_TRUE(all_close(out.view(), c::out, kAtol, kRtol));
}

// An empty rank-1 slice has 0 rows. Used to be 0 / 0 in rows_of (UBSan: division by zero).
TEST(OpsRowwise, EmptyViewIsANoOp) {
    Tensor t({8});
    const TensorView empty = t.view().slice(3, 3);
    ops::softmax(empty, empty);
    ops::l2norm(empty, 1e-6f, empty);
    Tensor two_d({4, 16});
    const TensorView empty_rows = two_d.view().slice(2, 2);  // shape [0, 16]
    ops::softmax(empty_rows, empty_rows);
    SUCCEED();
}

TEST(OpsRowwiseDeathTest, BadArgumentsAbort) {
    const Tensor x({3, 16});
    const Tensor w_short({15});
    Tensor out({3, 16});
    EXPECT_DEATH(ops::rmsnorm(x.view(), w_short.view(), 1e-6f, out.view()), "weight length");
    // out overlapping x by one row: neither x itself nor disjoint
    Tensor big({4, 16});
    EXPECT_DEATH(ops::softmax(big.view().slice(0, 3), big.view().slice(1, 4)), "not overlap");
}

}  // namespace
}  // namespace bibbity
