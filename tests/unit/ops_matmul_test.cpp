#include <gtest/gtest.h>

#include <cstdint>

#include "op_fixtures.h"
#include "op_test_util.h"
#include "ops/ops.h"

namespace bibbity {
namespace {

namespace fx = fixtures;
using test::all_close;
using test::from_array;

// A K = 37 float32 dot product rounds 37 times. Each rounding is <= half an ulp of the
// running sum, so the error grows with K: atol 2e-5 for sums of order 1-10.
constexpr float kAtol = 2e-5f;
constexpr float kRtol = 1e-5f;

TEST(OpsMatmul, MatvecMatchesNumpy) {
    namespace c = fx::matvec;
    const Tensor w = from_array(c::w, {c::n, c::k});
    const Tensor x = from_array(c::x, {c::k});
    Tensor y({c::n});
    ops::matvec(w.view(), x.view(), y.view());
    EXPECT_TRUE(all_close(y.view(), c::out, kAtol, kRtol));
}

TEST(OpsMatmul, MatmulMatchesNumpy) {
    namespace c = fx::matmul;
    const Tensor x = from_array(c::x, {c::m, c::k});
    const Tensor w = from_array(c::w, {c::n, c::k});
    Tensor out({c::m, c::n});
    ops::matmul(x.view(), w.view(), out.view());
    EXPECT_TRUE(all_close(out.view(), c::out, kAtol, kRtol));
}

// Row m of x wᵀ is matvec(w, x[m]). Same loop, same order, so equal bit for bit. This is
// the decode/prefill link: prefill of M tokens = M decode-shaped products.
TEST(OpsMatmul, EachMatmulRowIsAMatvec) {
    namespace c = fx::matmul;
    const Tensor x = from_array(c::x, {c::m, c::k});
    const Tensor w = from_array(c::w, {c::n, c::k});
    Tensor out({c::m, c::n});
    ops::matmul(x.view(), w.view(), out.view());
    Tensor y({c::n});
    for (std::int64_t row = 0; row < c::m; ++row) {
        ops::matvec(w.view(), x.view().row(row), y.view());
        for (std::int64_t j = 0; j < c::n; ++j) {
            EXPECT_EQ(out.data()[row * c::n + j], y.data()[j]) << "row " << row << " col " << j;
        }
    }
}

// Identity weights: x Iᵀ = x exactly (each output is one product by 1 plus zeros).
TEST(OpsMatmul, IdentityWeightsReturnInput) {
    namespace c = fx::matmul;
    const Tensor x = from_array(c::x, {c::m, c::k});
    Tensor eye = Tensor::zeros({c::k, c::k});
    for (std::int64_t i = 0; i < c::k; ++i) {
        eye.data()[i * c::k + i] = 1.0f;
    }
    Tensor out({c::m, c::k});
    ops::matmul(x.view(), eye.view(), out.view());
    for (std::int64_t i = 0; i < x.numel(); ++i) {
        EXPECT_EQ(out.data()[i], x.data()[i]);
    }
}

TEST(OpsMatmulDeathTest, BadShapesAbort) {
    const Tensor w({7, 37});
    const Tensor x_wrong({36});
    Tensor y({7});
    EXPECT_DEATH(ops::matvec(w.view(), x_wrong.view(), y.view()), "x length");
    const Tensor xm({5, 37});
    Tensor out_wrong({5, 8});
    EXPECT_DEATH(ops::matmul(xm.view(), w.view(), out_wrong.view()), "out must be");
}

TEST(OpsMatmulDeathTest, OutputOverlappingInputAborts) {
    Tensor buf({2, 8});
    Tensor w({8, 8});
    // y is the same memory as x: writing y[0] would change x before later rows read it.
    EXPECT_DEATH(ops::matvec(w.view(), buf.view().row(0), buf.view().row(0)),
                 "y must not overlap x");
}

}  // namespace
}  // namespace bibbity
