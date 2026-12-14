#include <cstdint>

#include "ops/check_shapes.h"
#include "ops/ops.h"
#include "research/int4.h"

namespace bibbity::ops {

namespace {

// Dot product of two length-k float rows, accumulated in float32 in order. This is the
// naive version: one dependency chain, so it runs at FMA latency, not throughput (the FMA
// bench: 1 chain = ~10 GFLOP/s vs 139 with 16).
float dot(const float* a, const float* b, std::int64_t k) {
    float sum = 0.0f;
    for (std::int64_t i = 0; i < k; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

void check_no_overlap(ConstTensorView in, TensorView out, const char* msg) {
    BIBBITY_CHECK(!detail::overlaps(in.data(), in.numel(), out.data(), out.numel()), msg);
}

}  // namespace

void matvec(ConstTensorView w, ConstTensorView x, TensorView y) {
    BIBBITY_CHECK(w.rank() == 2 && x.rank() == 1 && y.rank() == 1,
                  "matvec: w must be [N, K], x [K], y [N]");
    BIBBITY_CHECK(w.is_contiguous() && x.is_contiguous() && y.is_contiguous(),
                  "matvec needs contiguous views");
    const std::int64_t n = w.shape(0);
    const std::int64_t k = w.shape(1);
    BIBBITY_CHECK(x.shape(0) == k, "matvec: x length must equal w's column count");
    BIBBITY_CHECK(y.shape(0) == n, "matvec: y length must equal w's row count");
    // Writing y[0] would change x (or w) before later rows read it.
    check_no_overlap(w, y, "matvec: y must not overlap w");
    check_no_overlap(x, y, "matvec: y must not overlap x");

    const float* pw = w.data();
    const float* px = x.data();
    float* py = y.data();
    for (std::int64_t row = 0; row < n; ++row) {
        py[row] = dot(pw + row * k, px, k);
    }
}

void matmul(ConstTensorView x, ConstTensorView w, TensorView out) {
    BIBBITY_CHECK(x.rank() == 2 && w.rank() == 2 && out.rank() == 2,
                  "matmul: x must be [M, K], w [N, K], out [M, N]");
    BIBBITY_CHECK(x.is_contiguous() && w.is_contiguous() && out.is_contiguous(),
                  "matmul needs contiguous views");
    const std::int64_t m = x.shape(0);
    const std::int64_t k = x.shape(1);
    const std::int64_t n = w.shape(0);
    BIBBITY_CHECK(w.shape(1) == k, "matmul: x and w must have the same K (columns)");
    BIBBITY_CHECK(out.shape(0) == m && out.shape(1) == n, "matmul: out must be [M, N]");
    check_no_overlap(x, out, "matmul: out must not overlap x");
    check_no_overlap(w, out, "matmul: out must not overlap w");

    // Both x's rows and w's rows are contiguous in K, so each output is a dot of two
    // contiguous runs: that's why the [out, in] weight layout suits x wᵀ.
    const float* px = x.data();
    const float* pw = w.data();
    float* po = out.data();
    for (std::int64_t i = 0; i < m; ++i) {
        for (std::int64_t j = 0; j < n; ++j) {
            po[i * n + j] = dot(px + i * k, pw + j * k, k);
        }
    }
}

namespace {
thread_local LinearScope::Mode g_linear_mode = LinearScope::Mode::ByShape;

bool use_small(ConstTensorView x) {
    return g_linear_mode == LinearScope::Mode::SmallBatch && x.shape(0) <= kSmallBatchMax;
}
}  // namespace

LinearScope::LinearScope(Mode mode) : prev_(g_linear_mode) { g_linear_mode = mode; }
LinearScope::~LinearScope() { g_linear_mode = prev_; }

void linear(ConstTensorView x, ConstTensorView w, TensorView out) {
    BIBBITY_CHECK(x.rank() == 2 && out.rank() == 2, "linear: x [T, K], out [T, N]");
    if (x.shape(0) == 1 && g_linear_mode != LinearScope::Mode::Prefill) {
        matvec_fast(w, x.row(0), out.row(0));
    } else if (use_small(x)) {
        matmul_small(x, w, out);
    } else {
        matmul_fast(x, w, out);
    }
}

void linear(ConstTensorView x, const Weight& w, TensorView out) {
    BIBBITY_CHECK(x.rank() == 2 && out.rank() == 2, "linear: x [T, K], out [T, N]");
    if (w.format() == WeightFormat::W4A8) {
        BIBBITY_CHECK(x.is_contiguous() && out.is_contiguous() && x.shape(1) == w.cols() &&
                      out.shape(0) == x.shape(0) && out.shape(1) == w.rows(),
                      "W4A8 linear needs contiguous [T,K] and [T,N]");
        check_no_overlap(x, out, "W4A8 linear overlaps input");
        w.packed().project(x.data(), out.data(), x.shape(0), 0, w.rows());
    } else if (w.format() == WeightFormat::F32) {
        linear(x, w.f32(), out);
    } else if (x.shape(0) == 1 && g_linear_mode != LinearScope::Mode::Prefill) {
        matvec_bf16(w.bf16(), x.row(0), out.row(0));
    } else if (use_small(x)) {
        matmul_small_bf16(x, w.bf16(), out);
    } else {
        matmul_bf16(x, w.bf16(), out);
    }
}

}  // namespace bibbity::ops
