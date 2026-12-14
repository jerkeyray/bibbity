#include "sched/thread_pool.h"

#include <pthread.h>
#include <pthread/qos.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <string_view>

#include "runtime/check.h"

namespace bibbity::sched {

namespace {

// next_ packs three fields so one compare-and-swap checks all of them:
//   bits 32-63  generation (which job)
//   bits 16-31  task count of that job
//   bits  0-15  next task index to claim
// A worker's claim succeeds only if the word still names the job it read fn_/ctx_ for, with
// tasks left. Once a job's tasks are all claimed the word never matches an older read
// again, so a late worker can't run a stale task or a half-published new one.
constexpr int kMaxTasks = 0xFFFF;

constexpr std::uint64_t pack(std::uint32_t gen, int n, int idx) {
    return (std::uint64_t{gen} << 32) | (static_cast<std::uint64_t>(n) << 16) |
           static_cast<std::uint64_t>(idx);
}
constexpr std::uint32_t gen_of(std::uint64_t w) { return static_cast<std::uint32_t>(w >> 32); }
constexpr int n_of(std::uint64_t w) { return static_cast<int>((w >> 16) & 0xFFFF); }
constexpr int idx_of(std::uint64_t w) { return static_cast<int>(w & 0xFFFF); }

// How long an idle worker spins before sleeping, by default. Long enough to cover the short
// gaps between the GEMVs of a decode step, short enough that workers give their cores back
// during longer stretches. A worker that never stops spinning never yields its core, so any
// other process can only run by preempting a worker mid-task, and the whole job then waits
// for it: with 10 threads, a 2 ms spin decoded at 46.8 tok/s and 50 us at 60.9
// (docs/notes/decode-accounting.md).
constexpr std::int64_t kDefaultSpinUs = 50;

using Clock = std::chrono::steady_clock;

std::int64_t ns_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count();
}

inline void cpu_relax() { __builtin_arm_yield(); }

}  // namespace

ThreadPool::ThreadPool(int n_threads) {
    BIBBITY_CHECK(n_threads >= 1, "ThreadPool: need at least one thread");
    if (const char* mode = std::getenv("BIBBITY_GEMV_SCHEDULE")) {
        const std::string_view name(mode);
        if (name == "baseline") gemv_policy_ = Policy::single;
        if (name == "weighted") {
            if (const char* map = std::getenv("BIBBITY_CPU_CLASSES")) classes_ = map;
            if (!classes_.empty() && classes_.size() == std::thread::hardware_concurrency() &&
                classes_.find_first_not_of("EP") == std::string::npos) {
                gemv_policy_ = Policy::weighted;
            }
        }
    }
    workers_.reserve(static_cast<std::size_t>(n_threads - 1));
    for (int i = 1; i < n_threads; ++i) workers_.emplace_back([this] { worker_loop(); });
}

ThreadPool::~ThreadPool() {
    stop_.store(true, std::memory_order_seq_cst);
    seq_.fetch_add(1, std::memory_order_seq_cst);
    {
        const std::lock_guard<std::mutex> lock(m_);
        cv_.notify_all();
    }
    for (std::thread& t : workers_) t.join();
}

void ThreadPool::dispatch(int n, RangeFn fn, void* ctx, Shape shape, Policy policy) {
    if (n <= 0) return;
    if (workers_.empty() || n == 1) {
        for (int i = 0; i < n; ++i) fn(ctx, i, i + 1);
        return;
    }
    BIBBITY_CHECK(n <= kMaxTasks, "ThreadPool::run: at most 65535 tasks");

    const bool timed = stats_on_.load(std::memory_order_relaxed);
    const auto t0 = timed ? Clock::now() : Clock::time_point{};

    // Only this thread writes jobs, so it can read the generation relaxed. All tasks of the
    // previous job are finished (we waited for done_), so no worker is using fn_/ctx_.
    const std::uint32_t gen = gen_of(next_.load(std::memory_order_relaxed)) + 1;
    policy_.store(policy, std::memory_order_relaxed);
    if (timed) pairs_.store(0, std::memory_order_relaxed);
    fn_.store(fn, std::memory_order_relaxed);
    ctx_.store(ctx, std::memory_order_relaxed);
    done_.store(0, std::memory_order_relaxed);
    next_.store(pack(gen, n, 0), std::memory_order_release);  // publishes the job

    // Wake the workers. seq_cst on both sides (here and in worker_loop) means a worker that
    // is about to sleep either sees the new seq_ or is counted in sleepers_ and notified.
    seq_.store(gen, std::memory_order_seq_cst);
    if (sleepers_.load(std::memory_order_seq_cst) > 0) {
        const std::lock_guard<std::mutex> lock(m_);
        cv_.notify_all();
    }

    if (!timed) {
        drain();  // the caller works too
        while (done_.load(std::memory_order_acquire) < n) cpu_relax();
        return;
    }
    const int mine = drain();
    const Clock::time_point t1 = Clock::now();
    while (done_.load(std::memory_order_acquire) < n) cpu_relax();
    const Clock::time_point t2 = Clock::now();
    st_.jobs += 1;
    // Each paired claim covers two units with one callback.
    const int claims = n - pairs_.load(std::memory_order_relaxed);
    st_.tasks += claims;
    st_.caller_tasks += mine;
    st_.run_ns += ns_between(t0, t2);
    st_.tail_ns += ns_between(t1, t2);
    for (auto& b : breakdown_) {
        if (!b.jobs) b.shape = shape;
        if (b.shape.rows != shape.rows || b.shape.cols != shape.cols ||
            std::string_view(b.shape.op) != shape.op) {
            continue;
        }
        ++b.jobs;
        b.tasks += claims;
        b.run_ns += ns_between(t0, t2);
        b.tail_ns += ns_between(t1, t2);
        break;
    }
}

void ThreadPool::reset_stats() {
    st_ = Stats{};
    breakdown_ = {};
    busy_ns_.store(0, std::memory_order_relaxed);
}

ThreadPool::Stats ThreadPool::stats() const {
    Stats s = st_;
    s.busy_ns = busy_ns_.load(std::memory_order_relaxed);
    return s;
}

int ThreadPool::drain() {
    int ran = 0;
    std::uint64_t w = next_.load(std::memory_order_acquire);
    // Publication also orders the caller's stats setting for this generation.
    const bool timed = stats_on_.load(std::memory_order_relaxed);
    const std::uint32_t gen = gen_of(w);
    const Policy policy = policy_.load(std::memory_order_relaxed);
    bool efficiency = false;
    if (policy == Policy::weighted && idx_of(w) < n_of(w)) {
        // A migration can stale this hint. Only the CAS grants ownership.
        std::size_t cpu = 0;
        efficiency = pthread_cpu_number_np(&cpu) == 0 && cpu < classes_.size() &&
                     classes_[cpu] == 'E';
    }
    const RangeFn fn = fn_.load(std::memory_order_relaxed);
    void* const ctx = ctx_.load(std::memory_order_relaxed);
    while (gen_of(w) == gen && idx_of(w) < n_of(w)) {
        const int width = claim_width(policy, efficiency, n_of(w) - idx_of(w), size());
        const auto end = w + static_cast<std::uint64_t>(width);
        if (next_.compare_exchange_weak(w, end, std::memory_order_acq_rel,
                                        std::memory_order_acquire)) {
            const auto start = timed ? Clock::now() : Clock::time_point{};
            fn(ctx, idx_of(w), idx_of(w) + width);
            // Publish the duration before the caller can observe job completion.
            if (timed) {
                busy_ns_.fetch_add(ns_between(start, Clock::now()), std::memory_order_relaxed);
                if (width == 2) pairs_.fetch_add(1, std::memory_order_relaxed);
            }
            ++ran;
            done_.fetch_add(width, std::memory_order_release);
            w = next_.load(std::memory_order_acquire);
        }
        // On failure w now holds the current word: the loop re-checks it.
    }
    return ran;
}

void ThreadPool::worker_loop() {
    // Decode is latency-sensitive: ask for the P cores first (macOS has no pinning; QoS is
    // the only lever, and it still lets the scheduler use E cores).
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    // Start from generation 0, the value before any job, not from whatever seq_ holds when
    // this thread gets going: a job published while the thread was starting up would
    // otherwise be skipped (it was: run() did all the work itself).
    std::uint32_t seen = 0;
    for (;;) {
        std::uint32_t s = seq_.load(std::memory_order_acquire);
        if (s == seen) {
            const auto spin_until = Clock::now() + std::chrono::microseconds(spin_us());
            int i = 0;
            while ((s = seq_.load(std::memory_order_acquire)) == seen) {
                cpu_relax();
                if ((++i & 1023) != 0) continue;
                if (Clock::now() < spin_until) continue;
                std::unique_lock<std::mutex> lock(m_);
                sleepers_.fetch_add(1, std::memory_order_seq_cst);
                cv_.wait(lock, [&] { return seq_.load(std::memory_order_seq_cst) != seen; });
                sleepers_.fetch_sub(1, std::memory_order_relaxed);
            }
        }
        seen = s;
        if (stop_.load(std::memory_order_acquire)) return;
        drain();
    }
}

namespace {
std::unique_ptr<ThreadPool>& global() {
    static std::unique_ptr<ThreadPool> p;
    return p;
}
}  // namespace

std::int64_t spin_us() {
    static const std::int64_t us = [] {
        if (const char* env = std::getenv("BIBBITY_SPIN_US")) {
            char* end = nullptr;
            const auto v = std::strtoll(env, &end, 10);
            if (end != env && *end == '\0' && v >= 0) return std::min<std::int64_t>(v, 1'000'000);
        }
        return kDefaultSpinUs;
    }();
    return us;
}

int default_threads() {
    if (const char* env = std::getenv("BIBBITY_THREADS")) {
        const auto n = std::strtol(env, nullptr, 10);
        if (n >= 1) return static_cast<int>(std::min(n, 256L));
    }
    // Leave two cores for the rest of the machine. Using all of them is fastest for a few
    // seconds on idle cores, then background work takes cores back mid-task: 10 threads
    // swung between 34 and 52 tok/s over a minute, 8 held 56-58.
    const unsigned hw = std::thread::hardware_concurrency();
    return hw <= 2 ? 1 : static_cast<int>(hw) - 2;
}

ThreadPool& pool() {
    std::unique_ptr<ThreadPool>& p = global();
    if (!p) p = std::make_unique<ThreadPool>(default_threads());
    return *p;
}

void set_threads(int n) {
    std::unique_ptr<ThreadPool>& p = global();
    p.reset();  // join the old workers first
    p = std::make_unique<ThreadPool>(n);
}

}  // namespace bibbity::sched
