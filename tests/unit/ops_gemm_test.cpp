// matmul_fast (the prefill matmul, Accelerate stand-in) against the naive matmul.
//
// Same two checks as ops_gemv_test.cpp:
//   - Exact: small-integer data, so every sum is exact in any order and the result must
//     match matmul bit for bit. Catches a wrong transpose flag or leading dimension, which
//     would still give plausible-looking floats.
//   - Close: random floats, within an fp32 summation-order tolerance (CR-2).
// Shapes: odd sizes, M = 2 (the smallest prefill), and the model's projections at a few
// chunk lengths. out sits between sentinels; x starts at an odd float offset.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>

#include "ops/ops.h"
#include "runtime/tensor.h"
#include "sample/rng.h"

namespace bibbity {
namespace {

struct Shape {
    std::int64_t m;  // tokens
    std::int64_t n;  // out features
    std::int64_t k;  // in features
};

const Shape kShapes[] = {
    {2, 1, 1},      {2, 3, 5},      {3, 7, 17},     {5, 13, 33},    {7, 31, 255},
    {17, 33, 1023}, {2, 4099, 1024},
    {24, 3584, 1024},  // ffn gate, up (short_chat's length)
    {64, 1024, 3584},  // ffn down
    {37, 6144, 1024},  // deltanet in_proj_qkv
    {64, 16, 1024},    // deltanet in_proj_a, in_proj_b
    {130, 1024, 2048}, // deltanet out_proj, attention o_proj
    {19, 4096, 1024},  // attention q_proj
};

constexpr float kSentinel = 12345.0f;
constexpr std::int64_t kPad = 3;

struct Case {
    Tensor w;
    Tensor xbuf;    // [kPad + m*k]: x starts at an odd offset
    Tensor outbuf;  // [kPad + m*n + kPad]
    Shape s;

    ConstTensorView x() const { return matrix<const float>(xbuf.data() + kPad, s.m, s.k); }
    TensorView out() { return matrix<float>(outbuf.data() + kPad, s.m, s.n); }

    // A contiguous [rows, cols] view starting anywhere in a buffer.
    template <class T>
    static BasicView<T> matrix(T* p, std::int64_t rows, std::int64_t cols) {
        return BasicView<T>(p, 2, Dims{rows, cols, 0, 0}, Dims{cols, 1, 0, 0});
    }
};

template <class Gen>
Case make_case(Shape s, Gen&& gen) {
    Case c{Tensor({s.n, s.k}), Tensor({kPad + s.m * s.k}), Tensor({kPad + s.m * s.n + kPad}), s};
    for (std::int64_t i = 0; i < c.w.numel(); ++i) c.w.data()[i] = gen();
    for (std::int64_t i = 0; i < c.xbuf.numel(); ++i) c.xbuf.data()[i] = gen();
    for (std::int64_t i = 0; i < c.outbuf.numel(); ++i) c.outbuf.data()[i] = kSentinel;
    return c;
}

::testing::AssertionResult sentinels_intact(const Case& c) {
    const float* p = c.outbuf.data();
    const std::int64_t end = kPad + c.s.m * c.s.n;
    for (std::int64_t i = 0; i < kPad; ++i) {
        if (p[i] != kSentinel || p[end + i] != kSentinel) {
            return ::testing::AssertionFailure() << "matmul_fast wrote outside out";
        }
    }
    return ::testing::AssertionSuccess();
}

TEST(OpsGemm, ExactOnIntegerData) {
    Rng rng(3);
    auto small_int = [&] { return static_cast<float>(static_cast<int>(rng.next() % 9) - 4); };
    for (const Shape s : kShapes) {
        SCOPED_TRACE(::testing::Message() << "m " << s.m << ", n " << s.n << ", k " << s.k);
        Case c = make_case(s, small_int);
        Tensor want({s.m, s.n});
        ops::matmul(c.x(), c.w.view(), want.view());
        ops::matmul_fast(c.x(), c.w.view(), c.out());
        ASSERT_TRUE(sentinels_intact(c));
        const float* got = c.out().data();
        for (std::int64_t i = 0; i < s.m * s.n; ++i) {
            ASSERT_EQ(got[i], want.data()[i]) << "row " << i / s.n << " col " << i % s.n;
        }
    }
}

TEST(OpsGemm, CloseOnRandomData) {
    Rng rng(4);
    auto uniform = [&] { return static_cast<float>(rng.uniform() * 2.0 - 1.0); };
    for (const Shape s : kShapes) {
        SCOPED_TRACE(::testing::Message() << "m " << s.m << ", n " << s.n << ", k " << s.k);
        Case c = make_case(s, uniform);
        ops::matmul_fast(c.x(), c.w.view(), c.out());
        ASSERT_TRUE(sentinels_intact(c));
        // Reference in double; tolerance as in ops_gemv_test.cpp: ~sqrt(k) roundings of the
        // magnitude sum|x w|, with a 16x margin.
        const float* x = c.x().data();
        const float* w = c.w.data();
        const float* got = c.out().data();
        for (std::int64_t i = 0; i < s.m; ++i) {
            for (std::int64_t j = 0; j < s.n; ++j) {
                double exact = 0.0;
                double mag = 0.0;
                for (std::int64_t t = 0; t < s.k; ++t) {
                    const double p = static_cast<double>(x[i * s.k + t]) * w[j * s.k + t];
                    exact += p;
                    mag += std::fabs(p);
                }
                const double tol =
                    16.0 * std::sqrt(static_cast<double>(s.k)) * 0x1.0p-24 * mag + 1e-30;
                ASSERT_LE(std::fabs(static_cast<double>(got[i * s.n + j]) - exact), tol)
                    << "row " << i << " col " << j;
            }
        }
    }
}

// linear sends T > 1 here: a 2-token linear must equal matmul_fast exactly.
TEST(OpsGemm, LinearDispatchesPrefillToMatmulFast) {
    Rng rng(5);
    auto uniform = [&] { return static_cast<float>(rng.uniform() * 2.0 - 1.0); };
    Case c = make_case({2, 33, 65}, uniform);
    Tensor a({2, 33});
    ops::linear(c.x(), c.w.view(), a.view());
    ops::matmul_fast(c.x(), c.w.view(), c.out());
    for (std::int64_t i = 0; i < 2 * 33; ++i) ASSERT_EQ(a.data()[i], c.out().data()[i]);
}

}  // namespace
}  // namespace bibbity
