// The thread pool: every task runs exactly once, run() waits for all of them, and the pool
// survives many back-to-back jobs (the decode pattern) and idle gaps long enough for the
// workers to fall asleep. The tsan preset runs these under ThreadSanitizer.

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>
#include <vector>

#include "sched/thread_pool.h"

namespace bibbity {
namespace {

using sched::ThreadPool;

// Runs n tasks that each bump their own slot, and checks every slot is exactly 1.
void expect_each_once(ThreadPool& pool, int n) {
    std::vector<std::atomic<int>> hits(static_cast<std::size_t>(n));
    auto task = [&](int i) { hits[static_cast<std::size_t>(i)].fetch_add(1); };
    pool.run(n, task);
    for (int i = 0; i < n; ++i) {
        ASSERT_EQ(hits[static_cast<std::size_t>(i)].load(), 1) << "task " << i << " of " << n;
    }
}

TEST(ThreadPool, ClaimWidthTracksRemainingWorkAndCore) {
    using P = ThreadPool::Policy;
    for (bool efficiency : {false, true}) {
        EXPECT_EQ(ThreadPool::claim_width(P::single, efficiency, 17, 8), 1);
        EXPECT_EQ(ThreadPool::claim_width(P::guided, efficiency, 17, 8), 2);
        EXPECT_EQ(ThreadPool::claim_width(P::weighted, efficiency, 17, 8),
                  efficiency ? 1 : 2);
        for (int left : {16, 1}) {
            EXPECT_EQ(ThreadPool::claim_width(P::guided, efficiency, left, 8), 1);
            EXPECT_EQ(ThreadPool::claim_width(P::weighted, efficiency, left, 8), 1);
        }
    }
}

TEST(ThreadPool, RangeJobsAlternateWithOrdinaryJobs) {
    using P = ThreadPool::Policy;
    for (int threads : {1, 4}) {
        ThreadPool pool(threads);
        for (int round = 0; round < 100; ++round) {
            const int n = round == 0 ? 65535 : round % 70;
            const bool timed = (round & 2) == 0;
            pool.enable_stats(timed);
            pool.reset_stats();
            std::vector<std::atomic<int>> hits(static_cast<std::size_t>(n));
            std::vector<int> result(static_cast<std::size_t>(n));
            std::atomic<int> claims{0};
            auto range = [&](int begin, int end) {
                if (begin == 0) std::this_thread::yield();
                ASSERT_GE(begin, 0);
                ASSERT_LE(end, n);
                ASSERT_GT(end, begin);
                ++claims;
                for (int i = begin; i < end; ++i) {
                    const auto slot = static_cast<std::size_t>(i);
                    if (++hits[slot] == 1) result[slot] = i + 1;
                }
            };
            if (round == 30) std::this_thread::sleep_for(std::chrono::milliseconds(5));
            pool.run_ranges(n, range, {"test", n, 0}, round % 2 ? P::guided : P::weighted);
            for (int i = 0; i < n; ++i) {
                const auto slot = static_cast<std::size_t>(i);
                ASSERT_EQ(hits[slot].load(), 1);
                ASSERT_EQ(result[slot], i + 1);
            }
            const int measured = timed && threads > 1 && n > 1 ? claims.load() : 0;
            EXPECT_EQ(pool.stats().tasks, measured);
            EXPECT_EQ(pool.breakdown()[0].tasks, measured);
            expect_each_once(pool, 19);
        }
    }
}

TEST(ThreadPool, EachTaskRunsOnce) {
    for (int threads : {1, 2, 4, 10}) {
        ThreadPool pool(threads);
        EXPECT_EQ(pool.size(), threads);
        for (int n : {0, 1, 2, 3, 7, 10, 40, 1000}) {
            SCOPED_TRACE(::testing::Message() << threads << " threads, " << n << " tasks");
            expect_each_once(pool, n);
        }
    }
}

// Plain (non-atomic) writes inside tasks must be visible to the caller after run() returns:
// that's the happens-before edge every op relies on. TSan flags it if it's missing.
TEST(ThreadPool, ResultsVisibleAfterRun) {
    ThreadPool pool(4);
    std::vector<std::int64_t> out(64);
    for (int round = 0; round < 2000; ++round) {
        auto task = [&](int i) { out[static_cast<std::size_t>(i)] = round * 100 + i; };
        pool.run(64, task);
        for (int i = 0; i < 64; ++i) {
            ASSERT_EQ(out[static_cast<std::size_t>(i)], round * 100 + i) << "round " << round;
        }
    }
}

TEST(ThreadPool, StatsStayWithinMeasurementWindow) {
    ThreadPool pool(4);
    for (int i = 0; i < 100; ++i) {
        pool.enable_stats(true);
        expect_each_once(pool, 40);
        const auto stats = pool.stats();
        EXPECT_EQ(stats.jobs, 1);
        EXPECT_EQ(stats.tasks, 40);
        EXPECT_GE(stats.run_ns, stats.tail_ns);
        EXPECT_GT(stats.busy_ns, 0);
        EXPECT_LE(stats.busy_ns, pool.size() * stats.run_ns);
        pool.enable_stats(false);
        pool.reset_stats();
        expect_each_once(pool, 40);
        EXPECT_EQ(pool.stats().jobs, 0);
        EXPECT_EQ(pool.stats().busy_ns, 0);
    }
}

// A job after an idle gap must still wake the workers and finish.
TEST(ThreadPool, WakesAfterIdle) {
    ThreadPool pool(4);
    expect_each_once(pool, 16);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    expect_each_once(pool, 16);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    expect_each_once(pool, 16);
}

// The work is actually spread: with tasks that block until several have started, run() can
// only finish quickly if more than one thread is running them. Checked right after construction
// (workers still starting up), while spinning, and after an idle gap long enough for them to be
// asleep.
void expect_parallel(ThreadPool& pool) {
    std::atomic<int> started{0};
    auto task = [&](int) {
        started.fetch_add(1);
        const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (started.load() < 2 && std::chrono::steady_clock::now() < give_up) {
        }
    };
    const auto t0 = std::chrono::steady_clock::now();
    pool.run(4, task);
    EXPECT_GE(started.load(), 2);
    EXPECT_LT(std::chrono::steady_clock::now() - t0, std::chrono::seconds(1))
        << "only the calling thread ran tasks";
}

TEST(ThreadPool, UsesMoreThanOneThread) {
    ThreadPool pool(4);
    expect_parallel(pool);  // right after construction
    expect_parallel(pool);  // workers spinning
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    expect_parallel(pool);  // workers asleep
}

TEST(ThreadPool, GlobalPoolResizes) {
    sched::set_threads(3);
    EXPECT_EQ(sched::pool().size(), 3);
    expect_each_once(sched::pool(), 50);
    sched::set_threads(sched::default_threads());
    EXPECT_EQ(sched::pool().size(), sched::default_threads());
}

}  // namespace
}  // namespace bibbity
