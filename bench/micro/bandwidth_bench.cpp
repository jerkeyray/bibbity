#include <arm_neon.h>
#include <benchmark/benchmark.h>
#include <pthread/qos.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

void BM_ReadBandwidth(benchmark::State& state) {
    const auto n_bytes = static_cast<std::size_t>(state.range(0));
    const std::size_t n = n_bytes / sizeof(float);

    std::vector<float> buf(n, 1.0f);

    for (auto _ : state) {
        float sum = 0.0f;
        for (std::size_t i = 0; i < n; ++i) {
            sum += buf[i];
        }
        benchmark::DoNotOptimize(sum);
    }

    state.SetBytesProcessed(state.iterations() * static_cast<std::int64_t>(n_bytes));
}

void BM_ReadBandwidth4(benchmark::State& state) {
    const auto n_bytes = static_cast<std::size_t>(state.range(0));
    const std::size_t n = n_bytes / sizeof(float);

    std::vector<float> buf(n, 1.0f);

    for (auto _ : state) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (std::size_t i = 0; i < n; i += 4) {
            s0 += buf[i];
            s1 += buf[i + 1];
            s2 += buf[i + 2];
            s3 += buf[i + 3];
        }
        benchmark::DoNotOptimize(s0 + s1 + s2 + s3);
    }

    state.SetBytesProcessed(state.iterations() * static_cast<std::int64_t>(n_bytes));
}

void BM_ReadBandwidth8(benchmark::State& state) {
    const auto n_bytes = static_cast<std::size_t>(state.range(0));
    const std::size_t n = n_bytes / sizeof(float);

    std::vector<float> buf(n, 1.0f);

    for (auto _ : state) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        for (std::size_t i = 0; i < n; i += 8) {
            s0 += buf[i];
            s1 += buf[i + 1];
            s2 += buf[i + 2];
            s3 += buf[i + 3];
            s4 += buf[i + 4];
            s5 += buf[i + 5];
            s6 += buf[i + 6];
            s7 += buf[i + 7];
        }
        benchmark::DoNotOptimize(s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7);
    }

    state.SetBytesProcessed(state.iterations() * static_cast<std::int64_t>(n_bytes));
}

// 16 sums as 4 explicit NEON registers (4 floats each): 4 independent fadd.4s chains.
// Written with intrinsics because the compiler won't reliably vectorize a float[16]
// accumulator array: it kept 16 scalar sums instead and ran at the 8-sum speed.
//
// Multithreaded with ->Threads(t): every thread runs this function at the same time,
// on its own buffer of range(0) / t bytes, so the total read stays range(0).
void BM_ReadBandwidth16(benchmark::State& state) {
    // Mark the thread urgent so macOS prefers P-cores (it can't be pinned to a core).
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

    // Round down to whole 16-float steps: 1 GiB / 3, 6 or 10 threads isn't a multiple of 16,
    // and the loop below reads 16 floats at a time, so a partial last step reads past the end.
    const std::size_t per_thread =
        static_cast<std::size_t>(state.range(0)) / static_cast<std::size_t>(state.threads());
    const std::size_t n = per_thread / sizeof(float) / 16 * 16;
    const std::size_t n_bytes = n * sizeof(float);

    std::vector<float> buf(n, 1.0f);
    const float* p = buf.data();

    for (auto _ : state) {
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f);
        for (std::size_t i = 0; i < n; i += 16) {
            a0 = vaddq_f32(a0, vld1q_f32(p + i));
            a1 = vaddq_f32(a1, vld1q_f32(p + i + 4));
            a2 = vaddq_f32(a2, vld1q_f32(p + i + 8));
            a3 = vaddq_f32(a3, vld1q_f32(p + i + 12));
        }
        const float32x4_t total = vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3));
        benchmark::DoNotOptimize(vaddvq_f32(total));
    }

    // Google Benchmark (1.9.1) sums every thread's wall time, so with t threads the rate
    // is divided by t. Scaling the bytes by t cancels that and reports machine bandwidth.
    state.SetBytesProcessed(state.iterations() * static_cast<std::int64_t>(n_bytes) *
                            state.threads());
}

// Same read as BM_ReadBandwidth16 but with C NEON chains (C x 4 floats per step), so the
// kernel itself is fast enough to tell L1 from L2. With 4 chains it tops out near 100 GiB/s,
// which is slower than L2, so the L1 -> L2 cliff stays hidden.
template <int C>
void BM_ReadChains(benchmark::State& state) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

    constexpr std::size_t kStep = 4 * C;
    const auto n_bytes = static_cast<std::size_t>(state.range(0));
    const std::size_t n = n_bytes / sizeof(float) / kStep * kStep;

    std::vector<float> buf(n, 1.0f);
    const float* p = buf.data();

    for (auto _ : state) {
        float32x4_t acc[C];
        for (int j = 0; j < C; ++j) {
            acc[j] = vdupq_n_f32(0.0f);
        }
        for (std::size_t i = 0; i < n; i += kStep) {
            for (int j = 0; j < C; ++j) {
                acc[j] = vaddq_f32(acc[j], vld1q_f32(p + i + 4 * j));
            }
        }
        float32x4_t total = acc[0];
        for (int j = 1; j < C; ++j) {
            total = vaddq_f32(total, acc[j]);
        }
        benchmark::DoNotOptimize(vaddvq_f32(total));
    }

    state.SetBytesProcessed(state.iterations() * static_cast<std::int64_t>(n * sizeof(float)));
}

// STREAM-style triad: a[i] = b[i] + s * c[i]. Reads two arrays and writes one, which is
// closer to a real kernel than a pure read. range(0) is the total size of the three arrays,
// split across threads like the read bench.
//
// Bytes are counted STREAM's way: 3 arrays per pass. A write to a line that isn't cached
// may first read it in (read-for-ownership), so real DRAM traffic can be up to 4 arrays.
void BM_Triad(benchmark::State& state) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

    const auto total_bytes =
        static_cast<std::size_t>(state.range(0)) / static_cast<std::size_t>(state.threads());
    const std::size_t n = total_bytes / 3 / sizeof(float) / 16 * 16;  // whole 16-float steps
    const std::size_t array_bytes = n * sizeof(float);

    std::vector<float> a(n, 0.0f);
    std::vector<float> b(n, 1.0f);
    std::vector<float> c(n, 2.0f);
    float* pa = a.data();
    const float* pb = b.data();
    const float* pc = c.data();
    const float32x4_t s = vdupq_n_f32(3.0f);

    for (auto _ : state) {
        for (std::size_t i = 0; i < n; i += 16) {
            vst1q_f32(pa + i, vfmaq_f32(vld1q_f32(pb + i), vld1q_f32(pc + i), s));
            vst1q_f32(pa + i + 4, vfmaq_f32(vld1q_f32(pb + i + 4), vld1q_f32(pc + i + 4), s));
            vst1q_f32(pa + i + 8, vfmaq_f32(vld1q_f32(pb + i + 8), vld1q_f32(pc + i + 8), s));
            vst1q_f32(pa + i + 12, vfmaq_f32(vld1q_f32(pb + i + 12), vld1q_f32(pc + i + 12), s));
        }
        // The stores are never read, so tell the compiler memory is observed: keeps them.
        benchmark::ClobberMemory();
    }

    // Same thread-time scaling as BM_ReadBandwidth16.
    state.SetBytesProcessed(state.iterations() * static_cast<std::int64_t>(3 * array_bytes) *
                            state.threads());
}

}  // namespace

BENCHMARK(BM_ReadBandwidth)
    ->Arg(64 << 10)
    ->Arg(std::int64_t{1} << 30)
    ->Unit(benchmark::kMicrosecond);

BENCHMARK(BM_ReadBandwidth4)
    ->Arg(64 << 10)
    ->Arg(std::int64_t{1} << 30)
    ->Unit(benchmark::kMicrosecond);

BENCHMARK(BM_ReadBandwidth8)
    ->Arg(64 << 10)
    ->Arg(std::int64_t{1} << 30)
    ->Unit(benchmark::kMicrosecond);

BENCHMARK(BM_ReadBandwidth16)
    ->Arg(64 << 10)
    ->Arg(std::int64_t{1} << 30)
    ->Unit(benchmark::kMicrosecond);

// Thread sweep: 1 GiB total, split across threads. 4 = the P-cores, 10 = every core.
// UseRealTime: bandwidth of the whole machine is bytes / wall-clock time.
BENCHMARK(BM_ReadBandwidth16)
    ->Name("BM_ReadBandwidth16_MT")
    ->Arg(std::int64_t{1} << 30)
    ->Threads(1)
    ->Threads(2)
    ->Threads(3)
    ->Threads(4)
    ->Threads(6)
    ->Threads(8)
    ->Threads(10)
    ->UseRealTime()
    ->Unit(benchmark::kMicrosecond);

// Cache cliffs: one thread, buffer size 16 KiB to 1 GiB in powers of 2. Bandwidth drops
// each time the buffer stops fitting in a cache level. 8 chains: fast enough to show L1
// (more chains measured no faster).
BENCHMARK_TEMPLATE(BM_ReadChains, 8)
    ->Name("BM_ReadChains8_Size")
    ->RangeMultiplier(2)
    ->Range(16 << 10, std::int64_t{1} << 30)
    ->Unit(benchmark::kMicrosecond);

// Triad thread sweep: 768 MiB total (3 x 256 MiB), split across threads.
BENCHMARK(BM_Triad)
    ->Arg(std::int64_t{768} << 20)
    ->Threads(1)
    ->Threads(2)
    ->Threads(4)
    ->Threads(6)
    ->Threads(8)
    ->Threads(10)
    ->UseRealTime()
    ->Unit(benchmark::kMicrosecond);
