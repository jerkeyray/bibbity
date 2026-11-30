// M6 prove-it: what picking a token costs over Qwen3.5's 248,320 logits, next to a decode
// step (~300 ms with naive kernels, and the goal is a few ms).
//
// The question is full sort (O(V log V)) vs selection (nth_element, O(V)) for top-k.
// top-p without top-k needs the full sort, so it's the expensive setting.

#include <benchmark/benchmark.h>
#include <pthread/qos.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "model/forward.h"
#include "runtime/tensor.h"
#include "sample/rng.h"
#include "sample/sampler.h"

namespace {

using namespace bibbity;

constexpr std::int64_t kVocab = 248320;

// Logits shaped like a real step: Gaussian noise (sum of uniforms), so most tokens are
// near the bottom and a few stand out. Fixed seed.
Tensor make_logits() {
    Tensor t({kVocab});
    Rng r(123);
    for (std::int64_t i = 0; i < kVocab; ++i) {
        double g = 0.0;
        for (int j = 0; j < 4; ++j) g += r.uniform();
        t.data()[i] = static_cast<float>((g - 2.0) * 3.0);
    }
    return t;
}

struct Cand {
    float logit;
    std::int32_t id;
};
struct Better {
    bool operator()(const Cand& a, const Cand& b) const {
        return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
    }
};

void fill(std::vector<Cand>& c, const float* l) {
    for (std::int64_t i = 0; i < kVocab; ++i) {
        c[static_cast<std::size_t>(i)] = Cand{l[i], static_cast<std::int32_t>(i)};
    }
}

// The building blocks on their own.

void BM_CopyOnly(benchmark::State& state) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    const Tensor l = make_logits();
    std::vector<Cand> c(kVocab);
    for (auto _ : state) {
        fill(c, l.data());
        benchmark::DoNotOptimize(c.data());
    }
}
BENCHMARK(BM_CopyOnly)->Unit(benchmark::kMicrosecond);

void BM_FullSort(benchmark::State& state) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    const Tensor l = make_logits();
    std::vector<Cand> c(kVocab);
    for (auto _ : state) {
        fill(c, l.data());
        std::sort(c.begin(), c.end(), Better{});
        benchmark::DoNotOptimize(c.data());
    }
}
BENCHMARK(BM_FullSort)->Unit(benchmark::kMicrosecond);

void BM_PartialSortTopK(benchmark::State& state) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    const Tensor l = make_logits();
    std::vector<Cand> c(kVocab);
    const auto k = state.range(0);
    for (auto _ : state) {
        fill(c, l.data());
        std::partial_sort(c.begin(), c.begin() + k, c.end(), Better{});
        benchmark::DoNotOptimize(c.data());
    }
}
BENCHMARK(BM_PartialSortTopK)
    ->Arg(20)
    ->Arg(1000)
    ->Arg(10000)
    ->Arg(50000)
    ->Unit(benchmark::kMicrosecond);

void BM_NthElementTopK(benchmark::State& state) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    const Tensor l = make_logits();
    std::vector<Cand> c(kVocab);
    const auto k = state.range(0);
    for (auto _ : state) {
        fill(c, l.data());
        std::nth_element(c.begin(), c.begin() + k - 1, c.end(), Better{});
        std::sort(c.begin(), c.begin() + k, Better{});
        benchmark::DoNotOptimize(c.data());
    }
}
BENCHMARK(BM_NthElementTopK)
    ->Arg(20)
    ->Arg(1000)
    ->Arg(10000)
    ->Arg(50000)
    ->Unit(benchmark::kMicrosecond);

// The real sampler, end to end.

void run_sampler(benchmark::State& state, const SamplingParams& p) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    const Tensor l = make_logits();
    Sampler s(kVocab, p);
    for (auto _ : state) {
        benchmark::DoNotOptimize(s.sample(l.view()));
    }
}

void BM_SampleGreedy(benchmark::State& state) { run_sampler(state, SamplingParams{}); }
BENCHMARK(BM_SampleGreedy)->Unit(benchmark::kMicrosecond);

void BM_SampleTemperatureOnly(benchmark::State& state) {
    SamplingParams p;
    p.temperature = 1.0f;
    run_sampler(state, p);
}
BENCHMARK(BM_SampleTemperatureOnly)->Unit(benchmark::kMicrosecond);

void BM_SampleRecommended(benchmark::State& state) { run_sampler(state, qwen_recommended(1)); }
BENCHMARK(BM_SampleRecommended)->Unit(benchmark::kMicrosecond);

void BM_SampleTopPOnly(benchmark::State& state) {
    SamplingParams p;
    p.temperature = 1.0f;
    p.top_p = 0.95f;
    run_sampler(state, p);
}
BENCHMARK(BM_SampleTopPOnly)->Unit(benchmark::kMicrosecond);

}  // namespace

namespace {

// argmax, as greedy decoding calls it (src/model/forward.cpp).
void BM_Argmax(benchmark::State& state) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    const bibbity::Tensor l = make_logits();
    for (auto _ : state) {
        benchmark::DoNotOptimize(bibbity::argmax(l.view()));
    }
}
BENCHMARK(BM_Argmax)->Unit(benchmark::kMicrosecond);

}  // namespace
