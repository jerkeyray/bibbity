#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>

#include "sched/thread_pool.h"

namespace bibbity::ops::detail {

constexpr std::int64_t kRows = 4;    // rows per group

// Below this many weight bytes the matvec runs on the calling thread (see gemv_bench:
// the pool's wake-up and join cost a few microseconds, which is ~100 KiB of reading).
constexpr std::int64_t kParallelMinBytes = std::int64_t{256} << 10;
// Rows per task: at least this many, a multiple of kRows. Small enough to balance P and E
// cores (tasks are claimed dynamically), big enough that claiming stays cheap.
constexpr std::int64_t kMinTaskRows = 32;

// Tasks per pool thread for one GEMV: BIBBITY_TASKS_PER_THREAD if set, else 4. A knob for
// measuring the tail (how long the last task keeps the others waiting), not a tuning flag.
inline std::int64_t tasks_per_thread() {
    static const std::int64_t n = [] {
        if (const char* env = std::getenv("BIBBITY_TASKS_PER_THREAD")) {
            const auto v = std::strtoll(env, nullptr, 10);
            if (v >= 1) return std::min<std::int64_t>(v, 128);
        }
        return std::int64_t{4};
    }();
    return n;
}

// Claim disjoint row ranges, aligned to four rows except for the final end.
template <class F>
void gemv_rows(sched::ThreadPool::Shape shape, std::int64_t bytes, F run_rows) {
    const auto n = shape.rows;
    sched::ThreadPool& pool = sched::pool();
    if (bytes < kParallelMinBytes || pool.size() == 1 || n < 2 * kMinTaskRows) {
        run_rows(0, n);
        return;
    }
    // Start with about four claims per thread. Guided scheduling halves the
    // final claims when both halves can still cover at least 32 rows.
    const std::int64_t want = static_cast<std::int64_t>(pool.size()) * tasks_per_thread();
    std::int64_t per = std::max(kMinTaskRows, (n + want - 1) / want);
    per = (per + kRows - 1) / kRows * kRows;
    const auto tasks = static_cast<int>((n + per - 1) / per);
    using Pool = sched::ThreadPool;
    if (pool.gemv_policy() != Pool::Policy::single && per >= 2 * kMinTaskRows) {
        const auto unit = (per / 2 + kRows - 1) / kRows * kRows;
        const auto units = (n + unit - 1) / unit;
        if (units <= 65535) {
            auto range = [&](int begin, int end) {
                run_rows(begin * unit, std::min(n, end * unit));
            };
            pool.run_ranges(static_cast<int>(units), range, shape, pool.gemv_policy());
            return;
        }
    }
    auto task = [&](int t) {
        const std::int64_t r0 = static_cast<std::int64_t>(t) * per;
        run_rows(r0, std::min(n, r0 + per));
    };
    pool.run(tasks, task, shape);
}

}  // namespace bibbity::ops::detail
