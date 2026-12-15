// How well does undoing DeltaNet steps (delta_rule_undo) recover the state on real text?
// Prefill a prompt with the recurrence log on, then rebuild every head's state from the log.
// At sampled positions t, step d = 1..7 tokens forward and undo them again, and compare the
// result with S_t. Also prints the gate distribution that sets the error amplification:
// each undo multiplies rounding error by 1/decay, and by 1/(decay (1 - beta kᵀk)) along k.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#include "layers/delta_rule.h"
#include "model/forward.h"
#include "sched/thread_pool.h"

namespace {
using namespace bibbity;

template <class T>
T checked(Result<T> result) {
    if (!result) {
        std::fprintf(stderr, "%s\n", result.error().c_str());
        std::exit(1);
    }
    return std::move(result).value();
}

std::vector<std::int32_t> read_ids(const char* path, std::int64_t vocab) {
    std::ifstream in(path);
    std::vector<std::int32_t> ids;
    std::int32_t id;
    while (in >> id) {
        if (id < 0 || id >= vocab) {
            std::fprintf(stderr, "token outside vocabulary in %s\n", path);
            std::exit(1);
        }
        ids.push_back(id);
    }
    if (!in.eof() || ids.empty()) {
        std::fprintf(stderr, "invalid or missing token file: %s\n", path);
        std::exit(1);
    }
    return ids;
}

double quantile(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    const auto i = static_cast<std::size_t>(q * static_cast<double>(v.size() - 1));
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(i), v.end());
    return v[i];
}

constexpr int kDepth = 7;      // most draft tokens a verify can reject
constexpr int kEvery = 32;     // sample a position every this many tokens
constexpr int kWarmup = 64;    // skip the first tokens, where S is still nearly empty

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: inverse_rollback <model_dir> <ids>\n");
        return 1;
    }
    const auto c = checked(load_config(argv[1]));
    auto st = checked(Safetensors::open(checked(find_checkpoint(argv[1]))));
    const auto w = checked(load_weights(st, c));
    auto ids = read_ids(argv[2], c.vocab);
    if (ids.size() > 2048) ids.resize(2048);
    const auto T = static_cast<std::int64_t>(ids.size());
    if (T < kWarmup + kDepth) {
        std::fprintf(stderr, "need at least %d tokens\n", kWarmup + kDepth);
        return 1;
    }

    ModelState state = make_state(c, T);
    enable_recurrence_log(state, T);
    Workspace ws = make_workspace(c, kDefaultChunk, T);
    Tensor logits({c.vocab});
    prefill(w, c, ids, state, ws, logits.view());

    const std::int64_t H = c.lin_v_heads, Dk = c.lin_k_dim, Dv = c.lin_v_dim;
    const std::int64_t W = Dk + Dv + 2;
    std::vector<std::size_t> layers;
    for (std::size_t l = 0; l < state.delta.size(); ++l) {
        if (!state.delta[l].s.empty()) layers.push_back(l);
    }
    const auto heads = static_cast<int>(layers.size() * static_cast<std::size_t>(H));
    if (heads == 0) {
        std::fprintf(stderr, "no DeltaNet heads to study\n");
        return 1;
    }

    // errors[task][d - 1]: relative L2 error after undoing d tokens, one entry per position.
    std::vector<std::array<std::vector<double>, kDepth>> errors(static_cast<std::size_t>(heads));
    // bounds[task][d - 1]: the product of 1/(decay (1 - beta kᵀk)) over the undone tokens,
    // known before the recurrence runs, paired with errors.
    std::vector<std::array<std::vector<double>, kDepth>> bounds(static_cast<std::size_t>(heads));
    std::vector<double> rebuilt(static_cast<std::size_t>(heads));
    auto study = [&](int task) {
        const DeltaNetState& d = state.delta[layers[static_cast<std::size_t>(task / H)]];
        const std::int64_t h = task % H;
        std::vector<float> S(static_cast<std::size_t>(Dk * Dv)), base(S.size()), probe(S.size());
        std::vector<float> rc(static_cast<std::size_t>(Dv));
        auto entry = [&](std::int64_t t) { return d.log.data() + (t * H + h) * W; };
        auto step = [&](float* s, std::int64_t t) {
            const float* e = entry(t);
            layers::delta_rule_step(s, e, e + Dk, e[Dk + Dv], e[Dk + Dv + 1], nullptr, nullptr,
                                    rc.data(), Dk, Dv);
        };
        for (std::int64_t t = 0; t < T; ++t) {
            if (t >= kWarmup && t % kEvery == 0 && t + kDepth <= T) {
                base = S;
                for (int depth = 1; depth <= kDepth; ++depth) {
                    probe = base;
                    for (int i = 0; i < depth; ++i) step(probe.data(), t + i);
                    for (int i = depth - 1; i >= 0; --i) {
                        const float* e = entry(t + i);
                        layers::delta_rule_undo(probe.data(), e, e + Dk, e[Dk + Dv],
                                                e[Dk + Dv + 1], rc.data(), Dk, Dv);
                    }
                    double err = 0, ref = 0;
                    for (std::size_t j = 0; j < S.size(); ++j) {
                        const double diff = static_cast<double>(probe[j]) - base[j];
                        err += diff * diff;
                        ref += static_cast<double>(base[j]) * base[j];
                    }
                    // A non-finite result (a singular undo) or any error on a zero state
                    // counts as infinite, above every threshold.
                    double rel = ref > 0 ? std::sqrt(err / ref) : (err > 0 ? INFINITY : 0);
                    if (!std::isfinite(rel)) rel = INFINITY;
                    errors[static_cast<std::size_t>(task)][depth - 1].push_back(rel);
                    double amp = 1;
                    for (int i = 0; i < depth; ++i) {
                        const float* e = entry(t + i);
                        double kk = 0;
                        for (std::int64_t j = 0; j < Dk; ++j) kk += static_cast<double>(e[j]) * e[j];
                        amp /= std::fabs(static_cast<double>(e[Dk + Dv]) *
                                         (1.0 - e[Dk + Dv + 1] * kk));
                    }
                    bounds[static_cast<std::size_t>(task)][depth - 1].push_back(amp);
                }
            }
            step(S.data(), t);
        }
        // The rebuilt final state must be the layer's own, bit for bit.
        const float* live = d.s.data() + h * Dk * Dv;
        rebuilt[static_cast<std::size_t>(task)] =
            std::memcmp(S.data(), live, S.size() * sizeof(float)) == 0 ? 1.0 : 0.0;
    };
    sched::pool().run(heads, study);

    int exact = 0;
    for (double r : rebuilt) exact += r > 0 ? 1 : 0;
    std::printf("tokens %lld, heads %d (final replayed state bit-identical in %d)\n",
                static_cast<long long>(T), heads, exact);

    std::printf("\n| undone | median | p90 | p99 | max | > 1e-3 | > 1e-2 |\n");
    std::printf("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    for (int depth = 1; depth <= kDepth; ++depth) {
        std::vector<double> all;
        for (const auto& e : errors) all.insert(all.end(), e[depth - 1].begin(), e[depth - 1].end());
        const auto over = [&](double x) {
            return 100.0 * static_cast<double>(std::count_if(all.begin(), all.end(),
                                                             [x](double v) { return v > x; })) /
                   static_cast<double>(all.size());
        };
        std::printf("| %d | %.2e | %.2e | %.2e | %.2e | %.2f%% | %.2f%% |\n", depth,
                    quantile(all, 0.5), quantile(all, 0.9), quantile(all, 0.99),
                    *std::max_element(all.begin(), all.end()), over(1e-3), over(1e-2));
    }

    // A guard: undo a head only when its bound is at most tau, else restore a saved copy.
    // For each tau: share of (head, position) that would need a copy, and the worst error
    // among the heads that would be undone.
    std::printf("\n| undone | bound limit | heads copied | worst undone error | p99.9 undone error |\n");
    std::printf("| ---: | ---: | ---: | ---: | ---: |\n");
    for (int depth : {3, 7}) {
        for (double tau : {1e1, 1e2, 1e3, 1e4}) {
            std::vector<double> kept;
            std::size_t copied = 0, total = 0;
            for (std::size_t task = 0; task < errors.size(); ++task) {
                const auto& e = errors[task][depth - 1];
                const auto& b = bounds[task][depth - 1];
                for (std::size_t i = 0; i < e.size(); ++i) {
                    ++total;
                    if (b[i] > tau) {
                        ++copied;
                    } else {
                        kept.push_back(e[i]);
                    }
                }
            }
            std::printf("| %d | %.0e | %.1f%% | %.2e | %.2e |\n", depth, tau,
                        100.0 * static_cast<double>(copied) / static_cast<double>(total),
                        kept.empty() ? 0 : *std::max_element(kept.begin(), kept.end()),
                        quantile(kept, 0.999));
        }
    }

    // Worst heads at depth 7, and the gates that explain them.
    std::printf("\n| layer | head | median err at 7 | max err at 7 | min decay | max beta |\n");
    std::printf("| ---: | ---: | ---: | ---: | ---: | ---: |\n");
    std::vector<int> order(static_cast<std::size_t>(heads));
    for (int i = 0; i < heads; ++i) order[static_cast<std::size_t>(i)] = i;
    auto worst = [&](int task) {
        const auto& e = errors[static_cast<std::size_t>(task)][kDepth - 1];
        return *std::max_element(e.begin(), e.end());
    };
    std::sort(order.begin(), order.end(), [&](int a, int b) { return worst(a) > worst(b); });
    for (int r = 0; r < std::min(8, heads); ++r) {
        const int task = order[static_cast<std::size_t>(r)];
        const DeltaNetState& d = state.delta[layers[static_cast<std::size_t>(task / H)]];
        const std::int64_t h = task % H;
        float min_decay = 1, max_beta = 0;
        for (std::int64_t t = 0; t < T; ++t) {
            const float* e = d.log.data() + (t * H + h) * W;
            min_decay = std::min(min_decay, e[Dk + Dv]);
            max_beta = std::max(max_beta, e[Dk + Dv + 1]);
        }
        std::printf("| %zu | %lld | %.2e | %.2e | %.3g | %.4f |\n",
                    layers[static_cast<std::size_t>(task / H)], static_cast<long long>(h),
                    quantile(errors[static_cast<std::size_t>(task)][kDepth - 1], 0.5),
                    worst(task), min_decay, max_beta);
    }

    // Gate distribution over every (layer, head, token).
    std::vector<double> decays, betas, amp;
    for (std::size_t l : layers) {
        const DeltaNetState& d = state.delta[l];
        for (std::int64_t t = 0; t < T; ++t) {
            for (std::int64_t h = 0; h < H; ++h) {
                const float* e = d.log.data() + (t * H + h) * W;
                decays.push_back(e[Dk + Dv]);
                betas.push_back(e[Dk + Dv + 1]);
                double kk = 0;
                for (std::int64_t j = 0; j < Dk; ++j) kk += static_cast<double>(e[j]) * e[j];
                amp.push_back(1.0 / std::fabs(static_cast<double>(e[Dk + Dv]) *
                                              (1.0 - e[Dk + Dv + 1] * kk)));
            }
        }
    }
    std::printf("\n| quantity | p1 | p10 | median | p90 | p99 | p99.9 |\n");
    std::printf("| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    auto row = [](const char* name, const std::vector<double>& v) {
        std::printf("| %s | %.3g | %.3g | %.3g | %.3g | %.3g | %.3g |\n", name, quantile(v, 0.01),
                    quantile(v, 0.1), quantile(v, 0.5), quantile(v, 0.9), quantile(v, 0.99),
                    quantile(v, 0.999));
    };
    row("decay", decays);
    row("beta", betas);
    row("1/|decay (1-beta kk)|", amp);
}
