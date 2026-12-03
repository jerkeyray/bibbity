// M7: GEMV speed per decode weight shape, as a fraction of the measured ceilings (PR-1).
//
// Three versions of y = w x:
//   Naive       ops::matvec, the M1 oracle (one dependency chain per row)
//   Fast        ops::matvec_fast at 1, 4 and 10 threads (the "threads" arg). 4 threads mostly
//               land on the 4 P cores (QoS user-interactive); 10 uses the E cores too
//   Bf16        ops::matvec_bf16 at 1, 4 and 10 threads: bf16 weights (half the bytes), widened
//               in registers. GB/s counts bf16 bytes, so % of ceiling compares directly
//   Accelerate  cblas_sgemv, Apple's library, as an outside reference line. It may use more
//               than one core and Apple's matrix hardware, so read it as "what's possible
//               on this machine", not a like-for-like single-thread number.
//
// Weights come from DRAM, like in a real decode step: each token streams all ~3 GB, so no
// matrix is in cache when its turn comes. A [512, 1024] matrix is 2 MiB and would sit in
// the 16 MiB L2 if the bench reused it, measuring cache speed instead. So every benchmark
// cycles through enough copies of its matrix to cover kWorkingSet (well past L2).
//
// Counters:
//   bytes_per_second  weight bytes read (x and y are tiny next to w)
//   pct_1t            % of the 1-thread read ceiling, 69 GB/s
//   pct_all           % of the all-core read ceiling, 129 GB/s
//
//   ./build/release/bench/bibbity_bench --benchmark_filter=Gemv
//   ./build/release/bench/bibbity_bench --benchmark_filter='Gemv.*/3584/1024'

// The new CBLAS headers (the old cblas_sgemv declaration is deprecated since macOS 13.3).
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <benchmark/benchmark.h>
#include <pthread/qos.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "ops/ops.h"
#include "runtime/tensor.h"
#include "sched/thread_pool.h"

namespace {

using namespace bibbity;

constexpr double kCeil1Thread = 69e9;  // B/s, docs/machine-profile.md
constexpr double kCeilAll = 129e9;
constexpr std::int64_t kWorkingSet = std::int64_t{512} << 20;

// enough copies of a [n, k] matrix to cover the working set (at least one).
struct Weights {
    std::vector<Tensor> copies;
    std::vector<std::vector<std::uint16_t>> bf16;  // used instead of copies for Impl::Bf16
    Tensor x;
    Tensor y;

    Weights(std::int64_t n, std::int64_t k, bool as_bf16 = false) : x({k}), y({n}) {
        std::fill_n(x.data(), k, 1.0f);
        if (as_bf16) {
            const std::int64_t count = std::max<std::int64_t>(1, kWorkingSet / (n * k * 2));
            for (std::int64_t c = 0; c < count; ++c) {
                bf16.emplace_back(static_cast<std::size_t>(n * k), std::uint16_t{0x3A83});
            }
            return;
        }
        const std::int64_t bytes = n * k * 4;
        const std::int64_t count = std::max<std::int64_t>(1, kWorkingSet / bytes);
        copies.reserve(static_cast<std::size_t>(count));
        for (std::int64_t c = 0; c < count; ++c) {
            copies.emplace_back(std::initializer_list<std::int64_t>{n, k});
            std::fill_n(copies.back().data(), n * k, 0.001f);  // touch every page
        }
    }
};

enum class Impl { Naive, Fast, Bf16, Accelerate };

template <Impl impl>
void BM_Gemv(benchmark::State& state) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    const std::int64_t n = state.range(0);
    const std::int64_t k = state.range(1);
    if constexpr (impl == Impl::Fast || impl == Impl::Bf16) {
        sched::set_threads(static_cast<int>(state.range(2)));
    }
    Weights w(n, k, impl == Impl::Bf16);
    const std::size_t count = impl == Impl::Bf16 ? w.bf16.size() : w.copies.size();
    std::size_t next = 0;
    for (auto _ : state) {
        const std::size_t cur = next;
        next = next + 1 == count ? 0 : next + 1;
        if constexpr (impl == Impl::Bf16) {
            ops::matvec_bf16({w.bf16[cur].data(), n, k}, w.x.view(), w.y.view());
            benchmark::DoNotOptimize(w.y.data());
            benchmark::ClobberMemory();
            continue;
        }
        const Tensor& m = w.copies[cur];
        if constexpr (impl == Impl::Naive) {
            ops::matvec(m.view(), w.x.view(), w.y.view());
        } else if constexpr (impl == Impl::Fast) {
            ops::matvec_fast(m.view(), w.x.view(), w.y.view());
        } else {
            cblas_sgemv(CblasRowMajor, CblasNoTrans, static_cast<int>(n), static_cast<int>(k),
                        1.0f, m.data(), static_cast<int>(k), w.x.data(), 1, 0.0f, w.y.data(), 1);
        }
        benchmark::DoNotOptimize(w.y.data());
        benchmark::ClobberMemory();
    }
    const double bytes = static_cast<double>(n * k * (impl == Impl::Bf16 ? 2 : 4));
    const auto iters = static_cast<double>(state.iterations());
    state.SetBytesProcessed(static_cast<std::int64_t>(iters * bytes));
    state.counters["pct_1t"] =
        benchmark::Counter(iters * bytes / kCeil1Thread * 100.0, benchmark::Counter::kIsRate);
    state.counters["pct_all"] =
        benchmark::Counter(iters * bytes / kCeilAll * 100.0, benchmark::Counter::kIsRate);
}

// Every decode weight shape [out, in], biggest share of decode time first.
constexpr std::int64_t kShapes[][2] = {
    {248320, 1024},  // lm_head (tied embedding), 1 GB
    {3584, 1024},    // ffn gate, up
    {6144, 1024},    // deltanet in_proj_qkv
    {1024, 3584},    // ffn down
    {2048, 1024},    // deltanet in_proj_z
    {1024, 2048},    // deltanet out_proj, attention o_proj
    {4096, 1024},    // attention q_proj
    {512, 1024},     // attention k_proj, v_proj
    {16, 1024},      // deltanet in_proj_a, in_proj_b
};

void shapes(benchmark::internal::Benchmark* b) {
    b->ArgNames({"n", "k"});
    for (const auto& s : kShapes) b->Args({s[0], s[1]});
    b->Unit(benchmark::kMicrosecond);
}

void shapes_threads(benchmark::internal::Benchmark* b) {
    b->ArgNames({"n", "k", "threads"});
    for (const auto& s : kShapes) {
        for (std::int64_t t : {1, 4, 10}) b->Args({s[0], s[1], t});
    }
    b->Unit(benchmark::kMicrosecond);
    b->UseRealTime();  // wall time: CPU time only counts the calling thread
}

BENCHMARK(BM_Gemv<Impl::Naive>)->Name("Gemv/Naive")->Apply(shapes);
BENCHMARK(BM_Gemv<Impl::Fast>)->Name("Gemv/Fast")->Apply(shapes_threads);
BENCHMARK(BM_Gemv<Impl::Bf16>)->Name("Gemv/Bf16")->Apply(shapes_threads);
BENCHMARK(BM_Gemv<Impl::Accelerate>)->Name("Gemv/Accelerate")->Apply(shapes);

}  // namespace
