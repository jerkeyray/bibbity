#include "sched/thread_pool.h"

#include <pthread/qos.h>

#include <chrono>
#include <cstdlib>
#include <memory>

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

// How long an idle worker spins before sleeping. Long enough to cover the gaps inside a
// decode step (norms, the DeltaNet update, sampling: tens to hundreds of microseconds), short
// enough that an idle process doesn't burn cores for long.
constexpr auto kSpinFor = std::chrono::milliseconds(2);

inline void cpu_relax() { __builtin_arm_yield(); }

}  // namespace

ThreadPool::ThreadPool(int n_threads) {
    BIBBITY_CHECK(n_threads >= 1, "ThreadPool: need at least one thread");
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

void ThreadPool::run_raw(int n, TaskFn fn, void* ctx) {
    if (n <= 0) return;
    if (workers_.empty() || n == 1) {
        for (int i = 0; i < n; ++i) fn(ctx, i);
        return;
    }
    BIBBITY_CHECK(n <= kMaxTasks, "ThreadPool::run: at most 65535 tasks");

    // Only this thread writes jobs, so it can read the generation relaxed. All tasks of the
    // previous job are finished (we waited for done_), so no worker is using fn_/ctx_.
    const std::uint32_t gen = gen_of(next_.load(std::memory_order_relaxed)) + 1;
    fn_.store(fn, std::memory_order_relaxed);
    ctx_.store(ctx, std::memory_order_relaxed);
    done_.store(0, std::memory_order_relaxed);
    next_.store(pack(gen, n, 0), std::memory_order_release);  // publishes the three above

    // Wake the workers. seq_cst on both sides (here and in worker_loop) means a worker that
    // is about to sleep either sees the new seq_ or is counted in sleepers_ and notified.
    seq_.store(gen, std::memory_order_seq_cst);
    if (sleepers_.load(std::memory_order_seq_cst) > 0) {
        const std::lock_guard<std::mutex> lock(m_);
        cv_.notify_all();
    }

    drain();  // the caller works too
    while (done_.load(std::memory_order_acquire) < n) cpu_relax();
}

void ThreadPool::drain() {
    std::uint64_t w = next_.load(std::memory_order_acquire);
    const std::uint32_t gen = gen_of(w);
    const TaskFn fn = fn_.load(std::memory_order_relaxed);
    void* const ctx = ctx_.load(std::memory_order_relaxed);
    while (gen_of(w) == gen && idx_of(w) < n_of(w)) {
        if (next_.compare_exchange_weak(w, w + 1, std::memory_order_acq_rel,
                                        std::memory_order_acquire)) {
            fn(ctx, idx_of(w));
            done_.fetch_add(1, std::memory_order_release);
            w = next_.load(std::memory_order_acquire);
        }
        // On failure w now holds the current word: the loop re-checks it.
    }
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
            const auto spin_until = std::chrono::steady_clock::now() + kSpinFor;
            int i = 0;
            while ((s = seq_.load(std::memory_order_acquire)) == seen) {
                cpu_relax();
                if ((++i & 1023) != 0) continue;
                if (std::chrono::steady_clock::now() < spin_until) continue;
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

int default_threads() {
    if (const char* env = std::getenv("BIBBITY_THREADS")) {
        const int n = std::atoi(env);
        if (n >= 1) return n;
    }
    const unsigned hw = std::thread::hardware_concurrency();
    return hw == 0 ? 1 : static_cast<int>(hw);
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
