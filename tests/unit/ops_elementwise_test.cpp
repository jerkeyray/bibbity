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

constexpr std::int64_t kN = std::size(fx::add::a);

// add and mul: one float32 rounding of the exact result, which is what the float64
// reference rounded to float32 is too. So these match bit for bit: tolerance 0.
TEST(OpsElementwise, AddMatchesNumpyExactly) {
    const Tensor a = from_array(fx::add::a, {kN});
    const Tensor b = from_array(fx::add::b, {kN});
    Tensor out({kN});
    ops::add(a.view(), b.view(), out.view());
    EXPECT_TRUE(all_close(out.view(), fx::add::out, 0.0f, 0.0f));
}

TEST(OpsElementwise, MulMatchesNumpyExactly) {
    const Tensor a = from_array(fx::mul::a, {kN});
    const Tensor b = from_array(fx::mul::b, {kN});
    Tensor out({kN});
    ops::mul(a.view(), b.view(), out.view());
    EXPECT_TRUE(all_close(out.view(), fx::mul::out, 0.0f, 0.0f));
}

// sigmoid and silu go through std::exp, which is accurate to about 1 ulp, plus a divide:
// a few float32 ulps, so rtol 1e-6.
TEST(OpsElementwise, SigmoidMatchesNumpy) {
    const Tensor x = from_array(fx::sigmoid::x, {kN});
    Tensor out({kN});
    ops::sigmoid(x.view(), out.view());
    EXPECT_TRUE(all_close(out.view(), fx::sigmoid::out, 1e-7f, 1e-6f));
}

TEST(OpsElementwise, SiluMatchesNumpy) {
    const Tensor x = from_array(fx::silu::x, {kN});
    Tensor out({kN});
    ops::silu(x.view(), out.view());
    EXPECT_TRUE(all_close(out.view(), fx::silu::out, 1e-7f, 1e-6f));
}

TEST(OpsElementwise, SigmoidOfHugeInputsStaysFinite) {
    Tensor x({4});
    const float values[] = {-1e30f, -1000.0f, 1000.0f, 1e30f};
    std::copy(std::begin(values), std::end(values), x.data());
    Tensor out({4});
    ops::sigmoid(x.view(), out.view());
    EXPECT_EQ(out.data()[0], 0.0f);
    EXPECT_EQ(out.data()[1], 0.0f);
    EXPECT_EQ(out.data()[2], 1.0f);
    EXPECT_EQ(out.data()[3], 1.0f);
}

TEST(OpsElementwise, InPlaceGivesSameResult) {
    Tensor x = from_array(fx::silu::x, {kN});
    ops::silu(x.view(), x.view());  // out is the input
    EXPECT_TRUE(all_close(x.view(), fx::silu::out, 1e-7f, 1e-6f));

    Tensor a = from_array(fx::add::a, {kN});
    const Tensor b = from_array(fx::add::b, {kN});
    ops::add(a.view(), b.view(), a.view());  // a += b
    EXPECT_TRUE(all_close(a.view(), fx::add::out, 0.0f, 0.0f));
}

TEST(OpsElementwise, WorksOnAnyRank) {
    const Tensor a = from_array(fx::add::a, {2, 19});
    const Tensor b = from_array(fx::add::b, {2, 19});
    Tensor out({2, 19});
    ops::add(a.view(), b.view(), out.view());
    EXPECT_TRUE(all_close(out.view(), fx::add::out, 0.0f, 0.0f));
}

TEST(OpsElementwiseDeathTest, ShapeMismatchAborts) {
    const Tensor a({4});
    const Tensor b({5});
    Tensor out({4});
    EXPECT_DEATH(ops::add(a.view(), b.view(), out.view()), "inputs must have the same shape");
    EXPECT_DEATH(ops::silu(b.view(), out.view()), "out shape must match input");
}

// out shifted one float past x: each write would clobber the next input before it's read
// (silu gave 0.0 instead of 0.731 before this was checked).
TEST(OpsElementwiseDeathTest, ShiftedOverlapAborts) {
    Tensor t({9});
    const ConstTensorView in = t.view().slice(0, 8);
    const TensorView out = t.view().slice(1, 9);
    EXPECT_DEATH(ops::silu(in, out), "not overlap");
    EXPECT_DEATH(ops::add(in, in, out), "not overlap");
}

}  // namespace
}  // namespace bibbity
