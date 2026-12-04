#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "ops/check_shapes.h"
#include "ops/ops.h"

namespace bibbity::ops {

namespace {

void check_unary(ConstTensorView x, TensorView out) {
    BIBBITY_CHECK(x.is_contiguous() && out.is_contiguous(),
                  "elementwise op needs contiguous views");
    BIBBITY_CHECK(detail::same_shape(x, out), "elementwise op: out shape must match input");
    // In place is fine (element i is read before it's written). A shifted overlap isn't:
    // if out starts one float after x, writing out[i] overwrites x[i+1] before it's read.
    BIBBITY_CHECK(detail::same_or_disjoint(x.data(), x.numel(), out.data(), out.numel()),
                  "elementwise op: out must be the input itself or not overlap it");
}

void check_binary(ConstTensorView a, ConstTensorView b, TensorView out) {
    check_unary(a, out);
    BIBBITY_CHECK(b.is_contiguous(), "elementwise op needs contiguous views");
    BIBBITY_CHECK(detail::same_shape(a, b), "elementwise op: inputs must have the same shape");
    BIBBITY_CHECK(detail::same_or_disjoint(b.data(), b.numel(), out.data(), out.numel()),
                  "elementwise op: out must be the input itself or not overlap it");
}

// Sigmoid without overflow. The textbook 1 / (1 + exp(-x)) computes exp(-x), which
// overflows to inf for x below about -88 in float32. Strict IEEE math still gets the right
// answer (1 / inf = 0), but it leans on inf: the mirrored form exp(x) / (1 + exp(x)) gives
// inf / inf = NaN for large x, and fast-math builds (later, for speed) may assume inf never
// happens. Picking the branch by sign means exp() only ever sees a value <= 0, so it
// returns something in (0, 1] and nothing overflows.
//
// The exp is done in blocks by Accelerate's vectorized vvexpf: e = exp(-|x|), then
// sigmoid = 1 / (1 + e) for x >= 0 and e / (1 + e) below. Writes sigmoid(x) * (x if times_x,
// else 1). Elementwise, so in place is fine. A scalar exp per element was most of the time
// in silu-heavy layers: ~200K calls per decode step.
void sigmoid_block(const float* x, float* out, std::int64_t n, bool times_x) {
    constexpr int kBlock = 256;
    float e[kBlock];
    for (std::int64_t i0 = 0; i0 < n; i0 += kBlock) {
        const int m = static_cast<int>(std::min<std::int64_t>(kBlock, n - i0));
        for (int j = 0; j < m; ++j) e[j] = -std::fabs(x[i0 + j]);
        vvexpf(e, e, &m);
        for (int j = 0; j < m; ++j) {
            const float xi = x[i0 + j];
            const float s = xi >= 0.0f ? 1.0f / (1.0f + e[j]) : e[j] / (1.0f + e[j]);
            out[i0 + j] = times_x ? xi * s : s;
        }
    }
}

}  // namespace

// Each loop reads element i of every input before writing element i of out, so out may be
// the same buffer as an input (in place).

void add(ConstTensorView a, ConstTensorView b, TensorView out) {
    check_binary(a, b, out);
    const float* pa = a.data();
    const float* pb = b.data();
    float* po = out.data();
    const std::int64_t n = out.numel();
    for (std::int64_t i = 0; i < n; ++i) {
        po[i] = pa[i] + pb[i];
    }
}

void mul(ConstTensorView a, ConstTensorView b, TensorView out) {
    check_binary(a, b, out);
    const float* pa = a.data();
    const float* pb = b.data();
    float* po = out.data();
    const std::int64_t n = out.numel();
    for (std::int64_t i = 0; i < n; ++i) {
        po[i] = pa[i] * pb[i];
    }
}

void sigmoid(ConstTensorView x, TensorView out) {
    check_unary(x, out);
    sigmoid_block(x.data(), out.data(), out.numel(), false);
}

void silu(ConstTensorView x, TensorView out) {
    check_unary(x, out);
    sigmoid_block(x.data(), out.data(), out.numel(), true);
}

}  // namespace bibbity::ops
