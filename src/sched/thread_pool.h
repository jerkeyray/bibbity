#pragma once
// A persistent thread pool for decode-sized parallel loops.
//
// A decode step runs ~150 GEMVs, many of them 20-200 microseconds long. Starting threads per
// call (std::thread, std::async) costs tens of microseconds each time, and a condition
// variable wake is ~10-50 us on macOS. So the workers live for the whole process and, after
// a job, spin for a short while waiting for the next one before going to sleep. Short gaps
// between GEMVs can then avoid a condition variable wake.
//
// run(n, f) calls f(0) .. f(n-1), each exactly once, spread over the workers and the calling
// thread, and returns when all are done. Tasks are claimed dynamically (a shared counter), so
// fast P cores take more tasks than slow E cores. run() never allocates: the task is
// passed as a function pointer + context, not a std::function.
//
// Not reentrant: f must not call run() on the same pool, and only one thread may call run()
// at a time.

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace bibbity::sched {

class ThreadPool {
  public:
    // n_threads counts the calling thread: ThreadPool(1) starts no workers and runs
    // everything inline.
    explicit ThreadPool(int n_threads);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int size() const { return static_cast<int>(workers_.size()) + 1; }

    struct Shape {
        const char* op;  // static label
        std::int64_t rows, cols;
    };
    struct JobStats {
        Shape shape;
        std::int64_t jobs, tasks, run_ns, tail_ns;
    };
    // Bounded caller-only diagnostics. Totals still include overflow shapes.
    const auto& breakdown() const { return breakdown_; }

    template <class F>
    void run(int n, F& f, Shape shape = {"other", 0, 0}) {
        dispatch(n, [](void* ctx, int i, int) { (*static_cast<F*>(ctx))(i); },
                 &f, shape, Policy::single);
    }

    using TaskFn = void (*)(void* ctx, int i);
    void run_raw(int n, TaskFn fn, void* ctx) {
        auto task = [&](int i) { fn(ctx, i); };
        run(n, task);
    }

    enum class Policy { single, guided, weighted };
    // The callback owns [begin, end). Pair adjacent units in the bulk, then
    // hand out single units to everyone for the last wave.
    template <class F>
    void run_ranges(int n, F& f, Shape shape, Policy policy) {
        dispatch(n, [](void* ctx, int i, int end) { (*static_cast<F*>(ctx))(i, end); },
                 &f, shape, policy);
    }
    Policy gemv_policy() const { return gemv_policy_; }
    static int claim_width(Policy policy, bool efficiency, int left, int threads) {
        if (policy == Policy::single || left <= 2 * threads) return 1;
        return policy == Policy::weighted && efficiency ? 1 : 2;
    }

    // Optional counters, off by default. Call enable_stats(), reset_stats() and stats()
    // only between run() calls. Times sum parallel jobs since the last reset.
    struct Stats {
        std::int64_t jobs = 0;        // run() calls that went to the workers
        std::int64_t tasks = 0;       // callbacks in those jobs
        std::int64_t run_ns = 0;      // wall time inside those run() calls
        std::int64_t tail_ns = 0;     // caller waiting for workers after its own share
        std::int64_t busy_ns = 0;     // summed wall time in task bodies, including stalls
        std::int64_t caller_tasks = 0;  // tasks the calling thread ran itself
    };
    void enable_stats(bool on) { stats_on_.store(on, std::memory_order_relaxed); }
    void reset_stats();
    Stats stats() const;

  private:
    using RangeFn = void (*)(void*, int, int);
    void dispatch(int n, RangeFn fn, void* ctx, Shape shape, Policy policy);
    void worker_loop();
    Policy gemv_policy_ = Policy::guided;
    std::string classes_;
    std::atomic<Policy> policy_{Policy::single};
    // Claim and run tasks of the job published as `word`'s generation until none are left.
    // Returns how many tasks this thread ran.
    int drain();

    std::vector<std::thread> workers_;

    // The current job's function. Written by run() before it publishes the job in `next_`
    // (release); read by workers after they see it (acquire). Atomics so a late worker
    // reading them while run() writes the next job is not a data race: its claim then fails
    // and it discards what it read.
    std::atomic<RangeFn> fn_{nullptr};
    std::atomic<void*> ctx_{nullptr};

    // Generation (bits 32-63), task count (16-31) and next task to claim (0-15), packed so a
    // claim (compare-and-swap) can only succeed for the job the worker read fn_/ctx_ for.
    alignas(128) std::atomic<std::uint64_t> next_{0};
    alignas(128) std::atomic<int> done_{0};  // units finished in the current job
    // Wake-up: the generation workers watch, and how many are asleep on cv_. Sleeping uses a
    // mutex + condition variable, not std::atomic::wait: with Apple clang 21's libc++
    // headers against the system libc++, notify_all didn't wake a waiting worker and the
    // destructor hung in join. Sleeping is the rare path, so its cost doesn't matter.
    alignas(128) std::atomic<std::uint32_t> seq_{0};
    std::atomic<int> sleepers_{0};
    std::atomic<bool> stop_{false};
    std::mutex m_;
    std::condition_variable cv_;

    std::atomic<bool> stats_on_{false};
    alignas(128) std::atomic<std::int64_t> busy_ns_{0};  // added to by every thread
    std::atomic<int> pairs_{0};  // timed range jobs only
    std::array<JobStats, 32> breakdown_{};
    Stats st_;  // the other counters: written only by the thread calling run()
};

// The process-wide pool, created on first use with default_threads() threads.
ThreadPool& pool();

// Recreate the process-wide pool with n threads (caller included). Not while a run() is in
// progress. For benches and the CLI's --threads.
void set_threads(int n);

// How long an idle worker spins before it sleeps: BIBBITY_SPIN_US if set, else 50 us.
std::int64_t spin_us();

// BIBBITY_THREADS if set, else every core but two (hw.ncpu - 2): decode is bandwidth-bound
// and the E cores add bandwidth (docs/machine-profile.md: 82 GB/s on the P cores, 129 on all
// 10), but a pool on every core is preempted by whatever else runs.
int default_threads();

}  // namespace bibbity::sched
