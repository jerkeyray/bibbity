// The fast GEMV: y = w x for one token (decode). Every decode-shaped product goes through
// here: all the layer projections and the 1 GB lm_head, about 3 GB of weights per token.
//
// Why it's shaped this way:
//   - GEMV is bandwidth-bound. Each weight is used once (2 flops per 4 bytes = 0.5
//     flop/byte, far below the 2-7 flop/byte ridge points in docs/machine-profile.md), so the
//     goal is to read w at DRAM speed, not to do math fast.
//   - The naive loop does one fma per element on a single running sum: every add waits ~4
//     cycles for the previous one, so it reads 10 GB/s whatever the shape. Here each row
//     keeps 4 vector accumulators (16 lanes): 16 independent chains, so loads and fmas
//     overlap and the loop is limited by memory, not latency.
//   - 4 rows at a time: x (at most 3,584 floats = 14 KiB, it lives in L1) is loaded once per
//     4 rows, and 4 sequential streams of w keep the prefetchers busy. 16 accumulators + 4 x
//     + 4 w registers = 24 of the 32 NEON registers.
//   - Threads: rows are split into tasks on the process-wide pool (sched/thread_pool.h).
//     Each row is computed by exactly one thread, start to finish, in a fixed order, so the
//     result is bit-identical for any thread count or split. Small matrices run on the
//     calling thread: waking the pool costs more than reading 64 KiB.
//
// Summation order per row (identical in the 4-row and 1-row paths, so grouping doesn't
// change results): lane-wise partial sums over 16-float steps in 4 accumulators, combined as
// (a0 + a1) + (a2 + a3), reduced across lanes, then the scalar tail (K mod 16) added in order.
//
// Contract (see ops.h): w [N, K], x [K], y [N], contiguous; y overlaps neither w nor x; x may
// start at any float offset (NEON loads don't need alignment). Checked by
// tests/unit/ops_gemv_test.cpp, measured by bench/micro/gemv_bench.cpp.

#include <arm_neon.h>

#include <algorithm>
#include <cstdint>

#include "ops/check_shapes.h"
#include "ops/ops.h"
#include "sched/thread_pool.h"

namespace bibbity::ops {

namespace {

constexpr std::int64_t kStep = 16;   // floats per inner iteration, per row
constexpr std::int64_t kRows = 4;    // rows per group

// Below this many weight bytes the matvec runs on the calling thread (see gemv_bench:
// the pool's wake-up and join cost a few microseconds, which is ~100 KiB of reading).
constexpr std::int64_t kParallelMinBytes = std::int64_t{256} << 10;
// Rows per task: at least this many, a multiple of kRows. Small enough to balance P and E
// cores (tasks are claimed dynamically), big enough that claiming stays cheap.
constexpr std::int64_t kMinTaskRows = 32;

inline float finish(float32x4_t a0, float32x4_t a1, float32x4_t a2, float32x4_t a3,
                    const float* w, const float* x, std::int64_t k0, std::int64_t k) {
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (std::int64_t j = k0; j < k; ++j) s += w[j] * x[j];
    return s;
}

// One row. Same order as one row of rows4.
float row1(const float* w, const float* x, std::int64_t k) {
    float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
    const std::int64_t kv = k - k % kStep;
    for (std::int64_t j = 0; j < kv; j += kStep) {
        a0 = vfmaq_f32(a0, vld1q_f32(w + j), vld1q_f32(x + j));
        a1 = vfmaq_f32(a1, vld1q_f32(w + j + 4), vld1q_f32(x + j + 4));
        a2 = vfmaq_f32(a2, vld1q_f32(w + j + 8), vld1q_f32(x + j + 8));
        a3 = vfmaq_f32(a3, vld1q_f32(w + j + 12), vld1q_f32(x + j + 12));
    }
    return finish(a0, a1, a2, a3, w, x, kv, k);
}

// Four consecutive rows starting at w (row stride k), sharing each load of x.
void rows4(const float* w, const float* x, std::int64_t k, float* y) {
    const float* w0 = w;
    const float* w1 = w + k;
    const float* w2 = w + 2 * k;
    const float* w3 = w + 3 * k;
    float32x4_t r0a = vdupq_n_f32(0), r0b = r0a, r0c = r0a, r0d = r0a;
    float32x4_t r1a = r0a, r1b = r0a, r1c = r0a, r1d = r0a;
    float32x4_t r2a = r0a, r2b = r0a, r2c = r0a, r2d = r0a;
    float32x4_t r3a = r0a, r3b = r0a, r3c = r0a, r3d = r0a;
    const std::int64_t kv = k - k % kStep;
    for (std::int64_t j = 0; j < kv; j += kStep) {
        const float32x4_t xa = vld1q_f32(x + j);
        const float32x4_t xb = vld1q_f32(x + j + 4);
        const float32x4_t xc = vld1q_f32(x + j + 8);
        const float32x4_t xd = vld1q_f32(x + j + 12);
        r0a = vfmaq_f32(r0a, vld1q_f32(w0 + j), xa);
        r0b = vfmaq_f32(r0b, vld1q_f32(w0 + j + 4), xb);
        r0c = vfmaq_f32(r0c, vld1q_f32(w0 + j + 8), xc);
        r0d = vfmaq_f32(r0d, vld1q_f32(w0 + j + 12), xd);
        r1a = vfmaq_f32(r1a, vld1q_f32(w1 + j), xa);
        r1b = vfmaq_f32(r1b, vld1q_f32(w1 + j + 4), xb);
        r1c = vfmaq_f32(r1c, vld1q_f32(w1 + j + 8), xc);
        r1d = vfmaq_f32(r1d, vld1q_f32(w1 + j + 12), xd);
        r2a = vfmaq_f32(r2a, vld1q_f32(w2 + j), xa);
        r2b = vfmaq_f32(r2b, vld1q_f32(w2 + j + 4), xb);
        r2c = vfmaq_f32(r2c, vld1q_f32(w2 + j + 8), xc);
        r2d = vfmaq_f32(r2d, vld1q_f32(w2 + j + 12), xd);
        r3a = vfmaq_f32(r3a, vld1q_f32(w3 + j), xa);
        r3b = vfmaq_f32(r3b, vld1q_f32(w3 + j + 4), xb);
        r3c = vfmaq_f32(r3c, vld1q_f32(w3 + j + 8), xc);
        r3d = vfmaq_f32(r3d, vld1q_f32(w3 + j + 12), xd);
    }
    y[0] = finish(r0a, r0b, r0c, r0d, w0, x, kv, k);
    y[1] = finish(r1a, r1b, r1c, r1d, w1, x, kv, k);
    y[2] = finish(r2a, r2b, r2c, r2d, w2, x, kv, k);
    y[3] = finish(r3a, r3b, r3c, r3d, w3, x, kv, k);
}

// Rows [r0, r1) of y = w x.
void rows(const float* w, const float* x, std::int64_t k, float* y, std::int64_t r0,
          std::int64_t r1) {
    std::int64_t r = r0;
    for (; r + kRows <= r1; r += kRows) rows4(w + r * k, x, k, y + r);
    for (; r < r1; ++r) y[r] = row1(w + r * k, x, k);
}

}  // namespace

void matvec_fast(ConstTensorView w, ConstTensorView x, TensorView y) {
    BIBBITY_CHECK(w.rank() == 2 && x.rank() == 1 && y.rank() == 1,
                  "matvec_fast: w must be [N, K], x [K], y [N]");
    BIBBITY_CHECK(w.is_contiguous() && x.is_contiguous() && y.is_contiguous(),
                  "matvec_fast needs contiguous views");
    const std::int64_t n = w.shape(0);
    const std::int64_t k = w.shape(1);
    BIBBITY_CHECK(x.shape(0) == k, "matvec_fast: x length must equal w's column count");
    BIBBITY_CHECK(y.shape(0) == n, "matvec_fast: y length must equal w's row count");
    BIBBITY_CHECK(!detail::overlaps(w.data(), w.numel(), y.data(), y.numel()),
                  "matvec_fast: y must not overlap w");
    BIBBITY_CHECK(!detail::overlaps(x.data(), x.numel(), y.data(), y.numel()),
                  "matvec_fast: y must not overlap x");

    const float* pw = w.data();
    const float* px = x.data();
    float* py = y.data();
    sched::ThreadPool& pool = sched::pool();
    if (n * k * 4 < kParallelMinBytes || pool.size() == 1 || n < 2 * kMinTaskRows) {
        rows(pw, px, k, py, 0, n);
        return;
    }
    // About 4 tasks per thread, so a fast P core can take more than a slow E core.
    const std::int64_t want = static_cast<std::int64_t>(pool.size()) * 4;
    std::int64_t per = std::max(kMinTaskRows, (n + want - 1) / want);
    per = (per + kRows - 1) / kRows * kRows;
    const auto tasks = static_cast<int>((n + per - 1) / per);
    auto task = [&](int t) {
        const std::int64_t r0 = static_cast<std::int64_t>(t) * per;
        rows(pw, px, k, py, r0, std::min(n, r0 + per));
    };
    pool.run(tasks, task);
}

}  // namespace bibbity::ops
