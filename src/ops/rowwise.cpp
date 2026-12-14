#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "ops/check_shapes.h"
#include "ops/ops.h"
#include "sched/thread_pool.h"

namespace bibbity::ops {

namespace {

// Shared checks: contiguous, out shaped like x, and out either is x or doesn't touch it.
// Exact aliasing is safe because each row is fully read (the sum, the max) before any of
// it is written. A partial overlap would let writes to one row corrupt the next row's input.
void check_row_op(ConstTensorView x, TensorView out) {
    BIBBITY_CHECK(x.rank() >= 1, "row op needs rank >= 1");
    BIBBITY_CHECK(x.is_contiguous() && out.is_contiguous(), "row op needs contiguous views");
    BIBBITY_CHECK(detail::same_shape(x, out), "row op: out shape must match input");
    BIBBITY_CHECK(detail::same_or_disjoint(x.data(), x.numel(), out.data(), out.numel()),
                  "row op: out must be x itself or not overlap it");
}

void check_weight(ConstTensorView x, ConstTensorView w) {
    BIBBITY_CHECK(w.rank() == 1 && w.is_contiguous(), "norm weight must be a contiguous 1-D view");
    BIBBITY_CHECK(w.shape(0) == x.shape(x.rank() - 1),
                  "norm weight length must equal the row length");
}

// 1 / sqrt(mean(x^2) + eps) for one row. Accumulates in float32 like the reference model
// (HF computes the norm in fp32); a 1024-float sum loses only a few ulps.
float inv_rms(const float* row, std::int64_t dim, float eps) {
    float sum_sq = 0.0f;
    for (std::int64_t i = 0; i < dim; ++i) {
        sum_sq += row[i] * row[i];
    }
    return 1.0f / std::sqrt(sum_sq / static_cast<float>(dim) + eps);
}

// Split rows across the pool when there are enough elements to pay for waking it.
// Each row keeps its own in-order sum, so results do not depend on the thread count.
// Decode-sized calls (one token) stay on the calling thread.
template <class F>
void for_rows(std::int64_t rows, std::int64_t dim, const char* name, F f) {
    constexpr std::int64_t kParallelMin = std::int64_t{1} << 16;
    constexpr std::int64_t kTaskElems = std::int64_t{1} << 14;
    sched::ThreadPool& pool = sched::pool();
    if (rows * dim < kParallelMin || rows < 2 || pool.size() == 1) {
        f(0, rows);
        return;
    }
    const std::int64_t per = std::max<std::int64_t>(1, kTaskElems / dim);
    auto task = [&](int t) {
        const std::int64_t begin = t * per;
        f(begin, std::min(rows, begin + per));
    };
    pool.run(static_cast<int>((rows + per - 1) / per), task, {name, rows, dim});
}

// Shared body of the two RMSNorms. `offset` is 1 for (1 + w) and 0 for plain w.
void rmsnorm_impl(ConstTensorView x, ConstTensorView w, float eps, float offset, TensorView out) {
    check_row_op(x, out);
    check_weight(x, w);
    const std::int64_t dim = x.shape(x.rank() - 1);
    const std::int64_t rows = detail::rows_of(x);
    const float* pw = w.data();
    const float* px = x.data();
    float* pout = out.data();
    for_rows(rows, dim, "rmsnorm", [=](std::int64_t r0, std::int64_t r1) {
        for (std::int64_t r = r0; r < r1; ++r) {
            const float* in = px + r * dim;
            float* o = pout + r * dim;
            const float scale = inv_rms(in, dim, eps);
            for (std::int64_t i = 0; i < dim; ++i) {
                // (x * scale) first, then the weight: the same order HF uses.
                o[i] = (in[i] * scale) * (offset + pw[i]);
            }
        }
    });
}

}  // namespace

constexpr std::int64_t kExpBlock = 1 << 20;

void softmax(ConstTensorView x, TensorView out) {
    check_row_op(x, out);
    const std::int64_t dim = x.shape(x.rank() - 1);
    const std::int64_t rows = detail::rows_of(x);
    for (std::int64_t r = 0; r < rows; ++r) {
        const float* in = x.data() + r * dim;
        float* o = out.data() + r * dim;

        // Pass 1: the row max. Without it, exp(1000) = inf and the row becomes inf/inf = NaN.
        float max = in[0];
        for (std::int64_t i = 1; i < dim; ++i) {
            max = in[i] > max ? in[i] : max;
        }
        // Pass 2: exp(x - max) is in (0, 1], and at least one term is exactly 1, so the
        // sum is >= 1: never 0, never overflowing.
        for (std::int64_t i = 0; i < dim; ++i) o[i] = in[i] - max;
        for (std::int64_t i0 = 0; i0 < dim; i0 += kExpBlock) {
            const int m = static_cast<int>(std::min<std::int64_t>(kExpBlock, dim - i0));
            vvexpf(o + i0, o + i0, &m);  // Accelerate's vectorized exp
        }
        float sum = 0.0f;
        for (std::int64_t i = 0; i < dim; ++i) sum += o[i];
        // Pass 3: normalize. One divide, then multiplies.
        const float inv = 1.0f / sum;
        for (std::int64_t i = 0; i < dim; ++i) {
            o[i] *= inv;
        }
    }
}

void rmsnorm_1p(ConstTensorView x, ConstTensorView w, float eps, TensorView out) {
    rmsnorm_impl(x, w, eps, 1.0f, out);
}

void rmsnorm(ConstTensorView x, ConstTensorView w, float eps, TensorView out) {
    rmsnorm_impl(x, w, eps, 0.0f, out);
}

void l2norm(ConstTensorView x, float eps, TensorView out) {
    check_row_op(x, out);
    const std::int64_t dim = x.shape(x.rank() - 1);
    const std::int64_t rows = detail::rows_of(x);
    const float* px = x.data();
    float* pout = out.data();
    for_rows(rows, dim, "l2norm", [=](std::int64_t r0, std::int64_t r1) {
        for (std::int64_t r = r0; r < r1; ++r) {
            const float* in = px + r * dim;
            float* o = pout + r * dim;
            float sum_sq = 0.0f;
            for (std::int64_t i = 0; i < dim; ++i) {
                sum_sq += in[i] * in[i];
            }
            const float scale = 1.0f / std::sqrt(sum_sq + eps);
            for (std::int64_t i = 0; i < dim; ++i) {
                o[i] = in[i] * scale;
            }
        }
    });
}

}  // namespace bibbity::ops
