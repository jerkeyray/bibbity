// matvec_fast (M7, the user's GEMV) against the naive matvec.
//
// Two kinds of check:
//   - Exact: small-integer data. Every product and partial sum is an integer below 2^24, so
//     fp32 adds them exactly in any order, and a correct kernel must match matvec bit for
//     bit. This catches indexing bugs (a skipped tail, a wrong row stride, an off-by-one
//     between threads) that a tolerance would hide on long rows.
//   - Close: random floats, within an fp32 summation-order tolerance (CR-2). Catches
//     precision mistakes the integer test can't (accumulating in fp16, say).
// Shapes: awkward sizes that aren't multiples of 4, 16 or a thread's share, plus every
// decode weight shape of the model. Inputs start at odd float offsets, and y sits between
// sentinels so a write past either end shows up.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include "ops/ops.h"
#include "runtime/tensor.h"
#include "sample/rng.h"

namespace bibbity {
namespace {

struct Shape {
    std::int64_t n;
    std::int64_t k;
};

// Tails and odd sizes, then the model's decode shapes [out, in] (lm_head's 248,320 rows
// are left to the bench: 1 GB per copy).
const Shape kShapes[] = {
    {1, 1},     {1, 7},     {3, 5},     {5, 17},     {13, 33},    {31, 255},  {17, 1023},
    {33, 4097}, {7, 16},    {64, 64},   {4099, 1024},
    {3584, 1024},  // ffn gate, up
    {1024, 3584},  // ffn down
    {6144, 1024},  // deltanet in_proj_qkv
    {2048, 1024},  // deltanet in_proj_z
    {16, 1024},    // deltanet in_proj_a, in_proj_b
    {1024, 2048},  // deltanet out_proj, attention o_proj
    {4096, 1024},  // attention q_proj (q and gate)
    {512, 1024},   // attention k_proj, v_proj
};

constexpr float kSentinel = 12345.0f;
constexpr std::int64_t kPad = 3;  // sentinels on each side of y, and x's float offset

// Fills a buffer with values from `gen`.
template <class Gen>
void fill(float* p, std::int64_t n, Gen&& gen) {
    for (std::int64_t i = 0; i < n; ++i) p[i] = gen();
}

struct Case {
    Tensor w;
    Tensor xbuf;  // [kPad + k]: x starts at an odd offset
    Tensor ybuf;  // [kPad + n + kPad]: y between sentinels
    std::int64_t n, k;

    ConstTensorView x() const { return xbuf.view().slice(kPad, kPad + k); }
    TensorView y() { return ybuf.view().slice(kPad, kPad + n); }
};

template <class Gen>
Case make_case(Shape s, Gen&& gen) {
    Case c{Tensor({s.n, s.k}), Tensor({kPad + s.k}), Tensor({kPad + s.n + kPad}), s.n, s.k};
    fill(c.w.data(), c.w.numel(), gen);
    fill(c.xbuf.data(), c.xbuf.numel(), gen);
    fill(c.ybuf.data(), c.ybuf.numel(), [] { return kSentinel; });
    return c;
}

::testing::AssertionResult sentinels_intact(const Case& c) {
    const float* p = c.ybuf.data();
    for (std::int64_t i = 0; i < kPad; ++i) {
        if (p[i] != kSentinel || p[kPad + c.n + i] != kSentinel) {
            return ::testing::AssertionFailure() << "matvec_fast wrote outside y";
        }
    }
    return ::testing::AssertionSuccess();
}

TEST(OpsGemv, ExactOnIntegerData) {
    Rng rng(1);
    auto small_int = [&] { return static_cast<float>(static_cast<int>(rng.next() % 9) - 4); };
    for (const Shape s : kShapes) {
        SCOPED_TRACE(::testing::Message() << "n " << s.n << ", k " << s.k);
        Case c = make_case(s, small_int);
        Tensor want({s.n});
        ops::matvec(c.w.view(), c.x(), want.view());
        ops::matvec_fast(c.w.view(), c.x(), c.y());
        ASSERT_TRUE(sentinels_intact(c));
        const float* got = c.y().data();
        for (std::int64_t i = 0; i < s.n; ++i) {
            ASSERT_EQ(got[i], want.data()[i]) << "row " << i;
        }
    }
}

TEST(OpsGemv, CloseOnRandomData) {
    Rng rng(2);
    auto uniform = [&] { return static_cast<float>(rng.uniform() * 2.0 - 1.0); };
    for (const Shape s : kShapes) {
        SCOPED_TRACE(::testing::Message() << "n " << s.n << ", k " << s.k);
        Case c = make_case(s, uniform);
        ops::matvec_fast(c.w.view(), c.x(), c.y());
        ASSERT_TRUE(sentinels_intact(c));
        // Reference in double. Tolerance: fp32 rounding error grows about like sqrt(k)
        // roundings of the magnitude sum|w x| (any summation order); 16x margin.
        const float* w = c.w.data();
        const float* x = c.x().data();
        const float* got = c.y().data();
        for (std::int64_t i = 0; i < s.n; ++i) {
            double exact = 0.0;
            double mag = 0.0;
            for (std::int64_t j = 0; j < s.k; ++j) {
                const double p = static_cast<double>(w[i * s.k + j]) * x[j];
                exact += p;
                mag += std::fabs(p);
            }
            const double tol =
                16.0 * std::sqrt(static_cast<double>(s.k)) * 0x1.0p-24 * mag + 1e-30;
            ASSERT_LE(std::fabs(static_cast<double>(got[i]) - exact), tol) << "row " << i;
        }
    }
}

}  // namespace
}  // namespace bibbity
