// Stream each main-model matrix once per sweep, in decode order. No recurrence,
// attention or sampling. The reciprocal of this time is not generation speed.
#include <pthread/qos.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <vector>

#include "model/weights.h"
#include "ops/ops.h"
#include "research/int4.h"
#include "sample/rng.h"
#include "sched/thread_pool.h"

namespace {

using namespace bibbity;
using Clock = std::chrono::steady_clock;
using Shape = std::pair<std::int64_t, std::int64_t>;

template <class T>
T checked(Result<T> result) {
    if (!result) {
        std::fprintf(stderr, "%s\n", result.error().c_str());
        std::exit(1);
    }
    return std::move(result).value();
}

struct Projection {
    Bf16Matrix w;
    research::Int4Matrix packed;
    Tensor x, y;
    std::vector<research::Int4Matrix::Activation> scratch;

    Projection(Bf16Matrix matrix, Rng& rng)
        : w(matrix), packed(w), x({w.cols}), y({w.rows}), scratch(w.cols / 64) {
        for (int i = 0; i < w.cols; ++i) x.data()[i] = static_cast<float>(rng.uniform() * 2 - 1);
    }

    void run(bool quantized) {
        if (quantized) packed.matvec(x.data(), y.data(), scratch);
        else ops::matvec_bf16(w, x.view(), y.view());
    }
};

struct Stats {
    int calls = 0;
    double error = 0, activation_error = 0, norm = 0;
    double us[2]{};
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: int4_sweep <model_dir>\n");
        return 1;
    }
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    const auto cfg = checked(load_config(argv[1]));
    const auto st = checked(Safetensors::open(checked(find_checkpoint(argv[1]))));
    const auto weights = checked(load_weights(st, cfg));
    std::vector<Projection> projections;
    Rng rng(42);
    auto add = [&](const Weight& w) { projections.emplace_back(w.bf16(), rng); };
    for (const auto& l : weights.layers) {
        if (l.type == LayerType::DeltaNet) {
            add(l.delta.in_proj_qkv);
            add(l.delta.in_proj_z);
            add(l.delta.in_proj_a);
            add(l.delta.in_proj_b);
            add(l.delta.out_proj);
        } else {
            add(l.attn.q_proj);
            add(l.attn.k_proj);
            add(l.attn.v_proj);
            add(l.attn.o_proj);
        }
        add(l.mlp.gate);
        add(l.mlp.up);
        add(l.mlp.down);
    }
    add(weights.embed);

    std::map<Shape, Stats> stats;
    double bytes[2]{};
    for (auto& p : projections) {
        auto& s = stats[{p.w.rows, p.w.cols}];
        ++s.calls;
        bytes[0] += static_cast<double>(p.w.rows * p.w.cols * 2);
        bytes[1] += static_cast<double>(p.packed.bytes());
        p.run(false);
        std::vector<float> ref(p.y.data(), p.y.data() + p.w.rows);
        p.run(true);
        for (int i = 0; i < p.w.rows; ++i) {
            const double d = static_cast<double>(p.y.data()[i]) - ref[i];
            s.error += d * d;
            s.norm += static_cast<double>(ref[i]) * ref[i];
        }
        // Isolate activation rounding by reusing the INT8 input with BF16 weights.
        Tensor rounded({p.w.cols});
        for (int j = 0; j < p.w.cols; ++j) {
            const auto& a = p.scratch[j / 64];
            rounded.data()[j] = a.scale * a.values[j % 64];
        }
        ops::matvec_bf16(p.w, rounded.view(), p.y.view());
        for (int i = 0; i < p.w.rows; ++i) {
            const double d = static_cast<double>(p.y.data()[i]) - ref[i];
            s.activation_error += d * d;
        }
    }
    std::vector<double> times[2];
    constexpr int repeats = 51;
    for (int i = -2; i < repeats; ++i) {
        for (int j = 0; j < 2; ++j) {
            const int q = (i + 2 + j) % 2;
            const auto start = Clock::now();
            for (auto& p : projections) p.run(q != 0);
            const std::chrono::duration<double, std::milli> elapsed = Clock::now() - start;
            if (i >= 0) times[q].push_back(elapsed.count());
        }
    }
    // Separate diagnostic pass to keep per-matrix clocks out of the main measurement.
    constexpr int traces = 15;
    for (int i = 0; i < traces; ++i) {
        for (int q : {0, 1}) {
            for (auto& p : projections) {
                const auto start = Clock::now();
                p.run(q != 0);
                const std::chrono::duration<double, std::micro> elapsed = Clock::now() - start;
                stats.at({p.w.rows, p.w.cols}).us[q] += elapsed.count() / traces;
            }
        }
    }
    std::printf("%d threads, %zu projections, %d paired sweeps\n", sched::pool().size(),
                projections.size(), repeats);
    for (int q : {0, 1}) {
        const double ms = median(times[q]);
        const double gbps = bytes[q] / 1e6 / ms;
        std::printf("%s %.2f MB, median %.3f ms, %.1f GB/s (%.1f%% of 129 GB/s)\n",
                    q ? "W4A8" : "BF16", bytes[q] / 1e6, ms, gbps, 100 * gbps / 129);
    }
    std::printf("speedup %.2fx\n", median(times[0]) / median(times[1]));
    std::printf("shape         calls   BF16 us   W4A8 us   relative L2 (W4A8 / A8 only)\n");
    for (const auto& [shape, s] : stats) {
        std::printf("%6lldx%-5lld %5d %9.1f %9.1f   %.4f / %.4f\n", shape.first, shape.second,
                    s.calls, s.us[0], s.us[1], std::sqrt(s.error / s.norm),
                    std::sqrt(s.activation_error / s.norm));
    }
}
