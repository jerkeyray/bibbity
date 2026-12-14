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
// bf16 weights (matvec_bf16): the same kernel with a different load. 16 bf16 values are two
// 8-lane loads; each half is widened to fp32 by shifting it into the top 16 bits of a 32-bit
// lane (vshll), which is exact. The lanes then line up with the fp32 path's, so the sums are
// identical, bit for bit, while each row reads half the bytes.
//
// Contract (see ops.h): w [N, K], x [K], y [N], contiguous; y overlaps neither w nor x; x may
// start at any float offset (NEON loads don't need alignment). Checked by
// tests/unit/ops_gemv_test.cpp, measured by bench/micro/gemv_bench.cpp.

#include <arm_neon.h>

#include <algorithm>
#include <cstdlib>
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

// Tasks per pool thread for one GEMV: BIBBITY_TASKS_PER_THREAD if set, else 4. A knob for
// measuring the tail (how long the last task keeps the others waiting), not a tuning flag.
std::int64_t tasks_per_thread() {
    static const std::int64_t n = [] {
        if (const char* env = std::getenv("BIBBITY_TASKS_PER_THREAD")) {
            const auto v = std::strtoll(env, nullptr, 10);
            if (v >= 1) return std::min<std::int64_t>(v, 128);
        }
        return std::int64_t{4};
    }();
    return n;
}

// How a kernel reads 16 consecutive weights as 4 fp32 vectors, and one weight as a float.
struct F32Load {
    using T = float;
    static void load16(const float* w, float32x4_t& a, float32x4_t& b, float32x4_t& c,
                       float32x4_t& d) {
        a = vld1q_f32(w);
        b = vld1q_f32(w + 4);
        c = vld1q_f32(w + 8);
        d = vld1q_f32(w + 12);
    }
    static float one(const float* w) { return *w; }
};

struct Bf16Load {
    using T = std::uint16_t;
    static void load16(const std::uint16_t* w, float32x4_t& a, float32x4_t& b, float32x4_t& c,
                       float32x4_t& d) {
        const uint16x8_t lo = vld1q_u16(w);
        const uint16x8_t hi = vld1q_u16(w + 8);
        // Shift each 16-bit value into the top half of a 32-bit lane: the fp32 bit pattern.
        a = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(lo), 16));
        b = vreinterpretq_f32_u32(vshll_high_n_u16(lo, 16));
        c = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(hi), 16));
        d = vreinterpretq_f32_u32(vshll_high_n_u16(hi, 16));
    }
    static float one(const std::uint16_t* w) { return bf16_to_float(*w); }
};

template <class L>
inline float finish(float32x4_t a0, float32x4_t a1, float32x4_t a2, float32x4_t a3,
                    const typename L::T* w, const float* x, std::int64_t k0, std::int64_t k) {
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (std::int64_t j = k0; j < k; ++j) s += L::one(w + j) * x[j];
    return s;
}

// One row. Same order as one row of rows4.
template <class L>
float row1(const typename L::T* w, const float* x, std::int64_t k) {
    float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
    const std::int64_t kv = k - k % kStep;
    for (std::int64_t j = 0; j < kv; j += kStep) {
        float32x4_t wa, wb, wc, wd;
        L::load16(w + j, wa, wb, wc, wd);
        a0 = vfmaq_f32(a0, wa, vld1q_f32(x + j));
        a1 = vfmaq_f32(a1, wb, vld1q_f32(x + j + 4));
        a2 = vfmaq_f32(a2, wc, vld1q_f32(x + j + 8));
        a3 = vfmaq_f32(a3, wd, vld1q_f32(x + j + 12));
    }
    return finish<L>(a0, a1, a2, a3, w, x, kv, k);
}

// Four consecutive rows starting at w (row stride k), sharing each load of x.
template <class L>
void rows4(const typename L::T* w, const float* x, std::int64_t k, float* y) {
    const typename L::T* w0 = w;
    const typename L::T* w1 = w + k;
    const typename L::T* w2 = w + 2 * k;
    const typename L::T* w3 = w + 3 * k;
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
        float32x4_t wa, wb, wc, wd;
        L::load16(w0 + j, wa, wb, wc, wd);
        r0a = vfmaq_f32(r0a, wa, xa);
        r0b = vfmaq_f32(r0b, wb, xb);
        r0c = vfmaq_f32(r0c, wc, xc);
        r0d = vfmaq_f32(r0d, wd, xd);
        L::load16(w1 + j, wa, wb, wc, wd);
        r1a = vfmaq_f32(r1a, wa, xa);
        r1b = vfmaq_f32(r1b, wb, xb);
        r1c = vfmaq_f32(r1c, wc, xc);
        r1d = vfmaq_f32(r1d, wd, xd);
        L::load16(w2 + j, wa, wb, wc, wd);
        r2a = vfmaq_f32(r2a, wa, xa);
        r2b = vfmaq_f32(r2b, wb, xb);
        r2c = vfmaq_f32(r2c, wc, xc);
        r2d = vfmaq_f32(r2d, wd, xd);
        L::load16(w3 + j, wa, wb, wc, wd);
        r3a = vfmaq_f32(r3a, wa, xa);
        r3b = vfmaq_f32(r3b, wb, xb);
        r3c = vfmaq_f32(r3c, wc, xc);
        r3d = vfmaq_f32(r3d, wd, xd);
    }
    y[0] = finish<L>(r0a, r0b, r0c, r0d, w0, x, kv, k);
    y[1] = finish<L>(r1a, r1b, r1c, r1d, w1, x, kv, k);
    y[2] = finish<L>(r2a, r2b, r2c, r2d, w2, x, kv, k);
    y[3] = finish<L>(r3a, r3b, r3c, r3d, w3, x, kv, k);
}

// Rows [r0, r1) of y = w x.
template <class L>
void rows(const typename L::T* w, const float* x, std::int64_t k, float* y, std::int64_t r0,
          std::int64_t r1) {
    std::int64_t r = r0;
    for (; r + kRows <= r1; r += kRows) rows4<L>(w + r * k, x, k, y + r);
    for (; r < r1; ++r) y[r] = row1<L>(w + r * k, x, k);
}

// y = w x over the pool. w: n rows of k elements of L::T.
template <class L>
void gemv(const typename L::T* pw, std::int64_t n, std::int64_t k, const float* px, float* py) {
    sched::ThreadPool& pool = sched::pool();
    const auto bytes = n * k * static_cast<std::int64_t>(sizeof(typename L::T));
    if (bytes < kParallelMinBytes || pool.size() == 1 || n < 2 * kMinTaskRows) {
        rows<L>(pw, px, k, py, 0, n);
        return;
    }
    // Start with about four claims per thread. Guided scheduling halves the
    // final claims when both halves can still cover at least 32 rows.
    const std::int64_t want = static_cast<std::int64_t>(pool.size()) * tasks_per_thread();
    std::int64_t per = std::max(kMinTaskRows, (n + want - 1) / want);
    per = (per + kRows - 1) / kRows * kRows;
    const auto tasks = static_cast<int>((n + per - 1) / per);
    using Pool = sched::ThreadPool;
    const Pool::Shape shape{sizeof(typename L::T) == 2 ? "bf16" : "fp32", n, k};
    if (pool.gemv_policy() != Pool::Policy::single && per >= 2 * kMinTaskRows) {
        const auto unit = (per / 2 + kRows - 1) / kRows * kRows;
        const auto units = (n + unit - 1) / unit;
        if (units <= 65535) {
            auto range = [&](int begin, int end) {
                rows<L>(pw, px, k, py, begin * unit, std::min(n, end * unit));
            };
            pool.run_ranges(static_cast<int>(units), range, shape, pool.gemv_policy());
            return;
        }
    }
    auto task = [&](int t) {
        const std::int64_t r0 = static_cast<std::int64_t>(t) * per;
        rows<L>(pw, px, k, py, r0, std::min(n, r0 + per));
    };
    pool.run(tasks, task, shape);
}

// ---- Small batches (speculative decoding's verification) ----------------------------------
// out[t] = w x[t] for a few tokens, reading each weight row once for all of them. Each token
// keeps its own 4 accumulators and is reduced by finish(), exactly like row1 (which sums in
// the same order as rows4), so out[t] is bit-identical to a one-token GEMV of x[t].

// One weight row against G tokens (G <= 4: 4G accumulators + 4 weight registers fit in 32).
template <class L, int G>
void row_tokens(const typename L::T* w, const float* x, std::int64_t k, float* y,
                std::int64_t y_stride) {
    float32x4_t acc[G][4];
    for (int t = 0; t < G; ++t) {
        for (int v = 0; v < 4; ++v) acc[t][v] = vdupq_n_f32(0);
    }
    const std::int64_t kv = k - k % kStep;
    for (std::int64_t j = 0; j < kv; j += kStep) {
        float32x4_t wv[4];
        L::load16(w + j, wv[0], wv[1], wv[2], wv[3]);
        for (int t = 0; t < G; ++t) {
            const float* xt = x + t * k + j;
            for (int v = 0; v < 4; ++v) {
                acc[t][v] = vfmaq_f32(acc[t][v], wv[v], vld1q_f32(xt + 4 * v));
            }
        }
    }
    for (int t = 0; t < G; ++t) {
        y[t * y_stride] =
            finish<L>(acc[t][0], acc[t][1], acc[t][2], acc[t][3], w, x + t * k, kv, k);
    }
}

// Rows [r0, r1) for M tokens: x [M, k], y [M, n] (row stride n).
template <class L>
void rows_tokens(const typename L::T* w, const float* x, std::int64_t m, std::int64_t k,
                 float* y, std::int64_t n, std::int64_t r0, std::int64_t r1) {
    for (std::int64_t r = r0; r < r1; ++r) {
        const typename L::T* wr = w + r * k;
        for (std::int64_t t = 0; t < m; t += 4) {
            const float* xt = x + t * k;
            float* yt = y + t * n + r;
            switch (std::min<std::int64_t>(4, m - t)) {
                case 1: row_tokens<L, 1>(wr, xt, k, yt, n); break;
                case 2: row_tokens<L, 2>(wr, xt, k, yt, n); break;
                case 3: row_tokens<L, 3>(wr, xt, k, yt, n); break;
                default: row_tokens<L, 4>(wr, xt, k, yt, n); break;
            }
        }
    }
}

template <class L>
void gemv_tokens(const typename L::T* pw, std::int64_t n, std::int64_t k, const float* px,
                 std::int64_t m, float* py) {
    sched::ThreadPool& pool = sched::pool();
    const auto bytes = n * k * static_cast<std::int64_t>(sizeof(typename L::T));
    if (bytes < kParallelMinBytes || pool.size() == 1 || n < 2 * kMinTaskRows) {
        rows_tokens<L>(pw, px, m, k, py, n, 0, n);
        return;
    }
    const std::int64_t want = static_cast<std::int64_t>(pool.size()) * 4;
    const std::int64_t per = std::max(kMinTaskRows, (n + want - 1) / want);
    const auto tasks = static_cast<int>((n + per - 1) / per);
    auto task = [&](int t) {
        const std::int64_t r0 = static_cast<std::int64_t>(t) * per;
        rows_tokens<L>(pw, px, m, k, py, n, r0, std::min(n, r0 + per));
    };
    pool.run(tasks, task);
}

void check_small(ConstTensorView x, std::int64_t n, std::int64_t k, TensorView out) {
    BIBBITY_CHECK(x.rank() == 2 && out.rank() == 2, "matmul_small: x [M, K], out [M, N]");
    BIBBITY_CHECK(x.is_contiguous() && out.is_contiguous(), "matmul_small needs contiguous views");
    BIBBITY_CHECK(x.shape(1) == k, "matmul_small: x and w must have the same K");
    BIBBITY_CHECK(out.shape(0) == x.shape(0) && out.shape(1) == n, "matmul_small: out [M, N]");
    BIBBITY_CHECK(!detail::overlaps(x.data(), x.numel(), out.data(), out.numel()),
                  "matmul_small: out must not overlap x");
}

void check_xy(std::int64_t n, std::int64_t k, ConstTensorView x, TensorView y,
              const void* w_begin, std::int64_t w_bytes) {
    BIBBITY_CHECK(x.rank() == 1 && y.rank() == 1, "matvec: x must be [K], y [N]");
    BIBBITY_CHECK(x.is_contiguous() && y.is_contiguous(), "matvec needs contiguous views");
    BIBBITY_CHECK(x.shape(0) == k, "matvec: x length must equal w's column count");
    BIBBITY_CHECK(y.shape(0) == n, "matvec: y length must equal w's row count");
    BIBBITY_CHECK(!detail::overlaps(x.data(), x.numel(), y.data(), y.numel()),
                  "matvec: y must not overlap x");
    const auto wb = reinterpret_cast<std::uintptr_t>(w_begin);
    const auto yb = reinterpret_cast<std::uintptr_t>(y.data());
    const auto y_bytes = static_cast<std::uintptr_t>(y.numel()) * sizeof(float);
    BIBBITY_CHECK(!(wb < yb + y_bytes && yb < wb + static_cast<std::uintptr_t>(w_bytes)),
                  "matvec: y must not overlap w");
}

}  // namespace

void matvec_fast(ConstTensorView w, ConstTensorView x, TensorView y) {
    BIBBITY_CHECK(w.rank() == 2 && w.is_contiguous(), "matvec_fast: w must be [N, K], contiguous");
    const std::int64_t n = w.shape(0);
    const std::int64_t k = w.shape(1);
    check_xy(n, k, x, y, w.data(), n * k * 4);
    gemv<F32Load>(w.data(), n, k, x.data(), y.data());
}

void matvec_bf16(Bf16Matrix w, ConstTensorView x, TensorView y) {
    check_xy(w.rows, w.cols, x, y, w.data, w.rows * w.cols * 2);
    gemv<Bf16Load>(w.data, w.rows, w.cols, x.data(), y.data());
}

void matmul_small(ConstTensorView x, ConstTensorView w, TensorView out) {
    BIBBITY_CHECK(w.rank() == 2 && w.is_contiguous(), "matmul_small: w must be [N, K]");
    check_small(x, w.shape(0), w.shape(1), out);
    gemv_tokens<F32Load>(w.data(), w.shape(0), w.shape(1), x.data(), x.shape(0), out.data());
}

void matmul_small_bf16(ConstTensorView x, Bf16Matrix w, TensorView out) {
    check_small(x, w.rows, w.cols, out);
    gemv_tokens<Bf16Load>(w.data, w.rows, w.cols, x.data(), x.shape(0), out.data());
}

}  // namespace bibbity::ops
