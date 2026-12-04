#include "research/lossy_checkpoint.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "model/forward.h"
#include "ops/ops.h"
#include "runtime/check.h"

namespace bibbity {

namespace {

// log(1 + e^x) without overflow, as in layers/deltanet.cpp.
double softplus(double x) {
    return std::fmax(x, 0.0) + std::log1p(std::exp(-std::fabs(x)));
}

std::int64_t n_delta_layers(const ModelConfig& c) {
    std::int64_t n = 0;
    for (LayerType t : c.layers) n += t == LayerType::DeltaNet ? 1 : 0;
    return n;
}

// KL(p || q) over softmax(a) and softmax(b), in nats, in double.
double kl_divergence(ConstTensorView a, ConstTensorView b) {
    const std::int64_t n = a.numel();
    const float* x = a.data();
    const float* y = b.data();
    const double mx = *std::max_element(x, x + n);
    const double my = *std::max_element(y, y + n);
    double zx = 0.0;
    double zy = 0.0;
    for (std::int64_t i = 0; i < n; ++i) {
        zx += std::exp(x[i] - mx);
        zy += std::exp(y[i] - my);
    }
    const double lzx = mx + std::log(zx);
    const double lzy = my + std::log(zy);
    double kl = 0.0;
    for (std::int64_t i = 0; i < n; ++i) {
        const double lp = x[i] - lzx;
        const double lq = y[i] - lzy;
        kl += std::exp(lp) * (lp - lq);
    }
    return std::max(kl, 0.0);
}

double rel_max_error(ConstTensorView a, ConstTensorView b) {
    double err = 0.0;
    double scale = 0.0;
    for (std::int64_t i = 0; i < a.numel(); ++i) {
        err = std::max(err, std::fabs(static_cast<double>(a.data()[i]) - b.data()[i]));
        scale = std::max(scale, std::fabs(static_cast<double>(a.data()[i])));
    }
    return scale > 0 ? err / scale : err;
}

}  // namespace

HeadHorizons measure_horizons(const ModelWeights& w, const ModelConfig& c,
                              std::span<const std::int32_t> tokens) {
    const auto T = static_cast<std::int64_t>(tokens.size());
    BIBBITY_CHECK(T > 0, "measure_horizons: empty prompt");
    const std::int64_t H = c.lin_v_heads;
    HeadHorizons hz(static_cast<std::size_t>(c.n_layers()));
    ModelState st = make_state(c, T);
    Workspace ws = make_workspace(c, T, T);  // one chunk: the observer sees the whole prompt
    Tensor logits({c.vocab});
    Tensor a({T, H});
    forward(w, c, tokens, st, ws, logits.view(), [&](std::string_view name, ConstTensorView x) {
        // "layer_07.mixer_in": the normed input to layer 7's mixer.
        constexpr std::string_view kPre = "layer_";
        constexpr std::string_view kPost = ".mixer_in";
        if (!name.starts_with(kPre) || !name.ends_with(kPost)) return;
        const std::string_view index =
            name.substr(kPre.size(), name.size() - kPre.size() - kPost.size());
        const auto l = static_cast<std::size_t>(std::stoi(std::string(index)));
        const LayerWeights& lw = w.layers[l];
        if (lw.type != LayerType::DeltaNet) return;
        // The same decay as deltanet.cpp: g = -exp(A_log) * softplus(a + dt_bias), per token.
        ops::linear(x, lw.delta.in_proj_a, a.view());
        hz[l].assign(static_cast<std::size_t>(H), 0.0);
        for (std::int64_t h = 0; h < H; ++h) {
            double g_sum = 0.0;
            for (std::int64_t t = 0; t < T; ++t) {
                g_sum += -std::exp(static_cast<double>(lw.delta.a_log.data()[h])) *
                         softplus(static_cast<double>(a.data()[t * H + h]) +
                                  lw.delta.dt_bias.data()[h]);
            }
            const double decay = std::exp(g_sum / static_cast<double>(T));
            hz[l][static_cast<std::size_t>(h)] = 1.0 / (1.0 - decay);
        }
    });
    return hz;
}

HeadMask keep_longest(const HeadHorizons& h, double fraction) {
    std::vector<std::tuple<double, std::size_t, std::size_t>> all;  // (horizon, layer, head)
    HeadMask keep(h.size());
    for (std::size_t l = 0; l < h.size(); ++l) {
        keep[l].assign(h[l].size(), false);
        for (std::size_t i = 0; i < h[l].size(); ++i) all.emplace_back(h[l][i], l, i);
    }
    std::stable_sort(all.begin(), all.end(),
                     [](const auto& a, const auto& b) { return std::get<0>(a) > std::get<0>(b); });
    const auto n =
        static_cast<std::size_t>(std::llround(fraction * static_cast<double>(all.size())));
    for (std::size_t i = 0; i < n && i < all.size(); ++i) {
        keep[std::get<1>(all[i])][std::get<2>(all[i])] = true;
    }
    return keep;
}

float round_to_bf16(float x) {
    if (std::isnan(x)) return x;
    auto bits = std::bit_cast<std::uint32_t>(x);
    // Add half an ulp of bf16, plus one if the kept part is odd (ties to even), then truncate.
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    return std::bit_cast<float>(bits & 0xFFFF0000u);
}

void degrade_state(ModelState& s, const HeadMask& keep, bool bf16) {
    BIBBITY_CHECK(keep.size() == s.delta.size(), "degrade_state: mask doesn't match the model");
    for (std::size_t l = 0; l < s.delta.size(); ++l) {
        Tensor& S = s.delta[l].s;
        if (S.empty()) continue;
        const std::int64_t H = S.shape(0);
        const std::int64_t per_head = S.numel() / H;
        BIBBITY_CHECK(static_cast<std::int64_t>(keep[l].size()) == H,
                      "degrade_state: mask doesn't match the heads");
        for (std::int64_t h = 0; h < H; ++h) {
            float* p = S.data() + h * per_head;
            if (!keep[l][static_cast<std::size_t>(h)]) {
                std::fill_n(p, per_head, 0.0f);
            } else if (bf16) {
                for (std::int64_t i = 0; i < per_head; ++i) p[i] = round_to_bf16(p[i]);
            }
        }
    }
}

std::int64_t lossy_bytes(const ModelConfig& c, const HeadMask& keep, bool bf16) {
    std::int64_t heads = 0;
    for (const auto& row : keep) heads += std::count(row.begin(), row.end(), true);
    const std::int64_t state = heads * c.lin_k_dim * c.lin_v_dim * (bf16 ? 2 : 4);
    const std::int64_t conv = n_delta_layers(c) * (c.conv_kernel - 1) * c.lin_qkv_dim() * 4;
    return state + conv;
}

HeadMask heads_with_horizon_at_most(const HeadHorizons& h, double max_horizon) {
    HeadMask m(h.size());
    for (std::size_t l = 0; l < h.size(); ++l) {
        m[l].assign(h[l].size(), false);
        for (std::size_t i = 0; i < h[l].size(); ++i) m[l][i] = h[l][i] <= max_horizon;
    }
    return m;
}

void replay_heads(ModelState& s, const HeadMask& replay, std::int64_t tokens, bool bf16) {
    BIBBITY_CHECK(replay.size() == s.delta.size(), "replay_heads: mask doesn't match the model");
    for (std::size_t l = 0; l < s.delta.size(); ++l) {
        DeltaNetState& d = s.delta[l];
        if (d.s.empty()) continue;
        const std::int64_t H = d.s.shape(0);
        const std::int64_t Dk = d.s.shape(1);
        const std::int64_t Dv = d.s.shape(2);
        const std::int64_t W = Dk + Dv + 2;
        std::int64_t n = 0;
        std::int64_t R = 1;
        if (tokens > 0) {
            BIBBITY_CHECK(!d.log.empty(), "replay_heads: recurrence log not enabled");
            R = d.log.shape(0);
            BIBBITY_CHECK(tokens <= R, "replay_heads: log holds fewer tokens than asked");
            n = std::min(tokens, d.logged);
        }
        std::vector<float> e(static_cast<std::size_t>(W));
        std::vector<float> rc(static_cast<std::size_t>(Dv));
        for (std::int64_t h = 0; h < H; ++h) {
            if (!replay[l][static_cast<std::size_t>(h)]) continue;
            float* S = d.s.data() + h * Dk * Dv;
            std::fill_n(S, Dk * Dv, 0.0f);
            for (std::int64_t t = d.logged - n; t < d.logged; ++t) {
                const float* src = d.log.data() + ((t % R) * H + h) * W;
                for (std::int64_t i = 0; i < W; ++i) {
                    e[static_cast<std::size_t>(i)] = bf16 ? round_to_bf16(src[i]) : src[i];
                }
                const float* kt = e.data();
                const float* vt = e.data() + Dk;
                const float dec = e[static_cast<std::size_t>(Dk + Dv)];
                const float bt = e[static_cast<std::size_t>(Dk + Dv + 1)];
                // The same update as layers/deltanet.cpp, in the same order, so a full replay
                // reproduces the state exactly.
                std::fill(rc.begin(), rc.end(), 0.0f);
                for (std::int64_t i = 0; i < Dk; ++i) {
                    float* row = S + i * Dv;
                    for (std::int64_t j = 0; j < Dv; ++j) {
                        row[j] *= dec;
                        rc[static_cast<std::size_t>(j)] += row[j] * kt[i];
                    }
                }
                for (std::int64_t j = 0; j < Dv; ++j) {
                    const auto u = static_cast<std::size_t>(j);
                    rc[u] = (vt[j] - rc[u]) * bt;
                }
                for (std::int64_t i = 0; i < Dk; ++i) {
                    float* row = S + i * Dv;
                    for (std::int64_t j = 0; j < Dv; ++j) {
                        row[j] += kt[i] * rc[static_cast<std::size_t>(j)];
                    }
                }
            }
        }
    }
}

std::int64_t replay_bytes(const ModelConfig& c, const HeadMask& keep, const HeadMask& replay,
                          std::int64_t tokens, bool bf16) {
    std::int64_t kept = 0;
    std::int64_t replayed = 0;
    for (const auto& row : keep) kept += std::count(row.begin(), row.end(), true);
    for (const auto& row : replay) replayed += std::count(row.begin(), row.end(), true);
    const std::int64_t b = bf16 ? 2 : 4;
    const std::int64_t conv = n_delta_layers(c) * (c.conv_kernel - 1) * c.lin_qkv_dim() * 4;
    return kept * c.lin_k_dim * c.lin_v_dim * b +
           replayed * tokens * (c.lin_k_dim + c.lin_v_dim + 2) * b + conv;
}

void run_lossy_checkpoint_sweep(const ModelWeights& w, const ModelConfig& c,
                                std::span<const std::int32_t> calib,
                                std::span<const std::int32_t> eval) {
    // 1. Horizons on the calibration text.
    const HeadHorizons hz = measure_horizons(w, c, calib);
    std::vector<double> all;
    for (const auto& row : hz) all.insert(all.end(), row.begin(), row.end());
    std::sort(all.begin(), all.end());
    auto pct = [&](double p) {
        return all[static_cast<std::size_t>(p * static_cast<double>(all.size() - 1))];
    };
    const auto short_heads =
        std::count_if(all.begin(), all.end(), [](double h) { return h <= 16; });
    const auto long_heads =
        std::count_if(all.begin(), all.end(), [](double h) { return h > 256; });
    std::printf("### Head memory horizons (calibrated on %zu tokens of real text)\n\n",
                calib.size());
    std::printf("%zu DeltaNet heads. Horizon = 1 / (1 - mean decay), in tokens: 10th percentile "
                "%.1f, median %.1f, 90th %.0f. %ld heads forget within 16 tokens, %ld remember "
                "more than 256.\n",
                all.size(), pct(0.1), pct(0.5), pct(0.9), static_cast<long>(short_heads),
                static_cast<long>(long_heads));

    // 2. Drift after resuming from each kind of lossy checkpoint.
    // keep: fraction of heads (longest memory first) whose state is stored; the rest are
    // zeroed. Or, with replay_horizon > 0: heads with a horizon up to that are rebuilt from
    // their last replay_tokens logged inputs (zeroed if 0), the others stored.
    struct Variant {
        const char* name;
        double keep;
        bool bf16;
        double replay_horizon = 0;
        std::int64_t replay_tokens = 0;
    };
    const Variant variants[] = {
        {"exact (fp32, all heads)", 1.0, false},
        {"bf16 state", 1.0, true},
        {"keep longest 75%, rest zeroed", 0.75, false},
        {"keep longest 50%, rest zeroed", 0.5, false},
        {"bf16, heads with horizon <= 4 zeroed", 1.0, true, 4, 0},
        {"bf16, horizon <= 4 replayed from 16 tokens", 1.0, true, 4, 16},
        {"bf16, horizon <= 8 replayed from 32 tokens", 1.0, true, 8, 32},
        {"bf16, horizon <= 16 replayed from 32 tokens", 1.0, true, 16, 32},
        {"bf16, horizon <= 16 replayed from 64 tokens", 1.0, true, 16, 64},
    };
    std::int64_t log_tokens = 1;
    for (const Variant& v : variants) log_tokens = std::max(log_tokens, v.replay_tokens);
    auto masks = [&](const Variant& v) {
        if (v.replay_horizon <= 0) {
            HeadMask none = keep_longest(hz, 0.0);
            return std::pair{keep_longest(hz, v.keep), none};
        }
        HeadMask replay = heads_with_horizon_at_most(hz, v.replay_horizon);
        HeadMask keep = replay;
        for (auto& row : keep) row.flip();
        return std::pair{keep, replay};
    };
    for (double hmax : {4.0, 8.0, 16.0}) {
        std::int64_t n = 0;
        for (const auto& row : heads_with_horizon_at_most(hz, hmax)) {
            n += std::count(row.begin(), row.end(), true);
        }
        std::printf("Heads with horizon <= %.0f: %lld.\n", hmax, static_cast<long long>(n));
    }
    constexpr std::int64_t kGreedy = 32;
    const std::int64_t positions[] = {512, 1536, 3072};  // where the checkpoint was taken
    const std::int64_t continues[] = {1, 16, 128};       // prompt tokens after it
    const std::int64_t max_ctx = 3072 + 128 + kGreedy;
    BIBBITY_CHECK(static_cast<std::int64_t>(eval.size()) >= max_ctx,
                  "lossy sweep: eval text too short");
    constexpr std::size_t kV = std::size(variants);
    constexpr std::size_t kD = std::size(continues);

    struct Acc {
        double kl[kD] = {};
        double rel[kD] = {};
        int top1 = 0;
        int runs = 0;
        std::int64_t matched = 0;
        std::int64_t worst = kGreedy;
    };
    Acc acc[kV];
    Workspace ws = make_workspace(c, kDefaultChunk, max_ctx);
    Tensor logits({c.vocab});
    Tensor exact({c.vocab});
    std::vector<std::int32_t> exact_greedy;

    // Continue `st` with tokens [p, p + d), then greedy-decode kGreedy tokens.
    auto continue_from = [&](ModelState& st, std::int64_t p, std::int64_t d, Tensor& out_logits,
                             std::vector<std::int32_t>& greedy) {
        forward(w, c, eval.subspan(static_cast<std::size_t>(p), static_cast<std::size_t>(d)), st,
                ws, out_logits.view());
        std::copy_n(out_logits.data(), c.vocab, logits.data());
        greedy.clear();
        for (std::int64_t i = 0; i < kGreedy; ++i) {
            const std::int32_t tok = argmax(logits.view());
            greedy.push_back(tok);
            const std::int32_t one[] = {tok};
            forward(w, c, one, st, ws, logits.view());
        }
    };

    for (const std::int64_t p : positions) {
        ModelState base = make_state(c, max_ctx);
        enable_recurrence_log(base, log_tokens);
        forward(w, c, eval.first(static_cast<std::size_t>(p)), base, ws, logits.view());
        for (std::size_t di = 0; di < kD; ++di) {
            const std::int64_t d = continues[di];
            {
                ModelState st = clone_state(base);
                continue_from(st, p, d, exact, exact_greedy);
            }
            for (std::size_t vi = 0; vi < kV; ++vi) {
                const Variant& v = variants[vi];
                ModelState st = clone_state(base);
                const auto [keep, replay] = masks(v);
                degrade_state(st, keep, v.bf16);
                replay_heads(st, replay, v.replay_tokens, v.bf16);
                Tensor got({c.vocab});
                std::vector<std::int32_t> greedy;
                continue_from(st, p, d, got, greedy);
                Acc& a = acc[vi];
                a.kl[di] += kl_divergence(exact.view(), got.view());
                a.rel[di] = std::max(a.rel[di], rel_max_error(exact.view(), got.view()));
                a.top1 += argmax(exact.view()) == argmax(got.view()) ? 1 : 0;
                std::int64_t m = 0;
                while (m < kGreedy && greedy[static_cast<std::size_t>(m)] ==
                                          exact_greedy[static_cast<std::size_t>(m)]) {
                    ++m;
                }
                a.matched += m;
                a.worst = std::min(a.worst, m);
                a.runs += 1;
            }
            std::fprintf(stderr, "  checkpoint at %lld, +%lld tokens: done\n",
                         static_cast<long long>(p), static_cast<long long>(d));
        }
    }

    const double full = static_cast<double>(lossy_bytes(c, keep_longest(hz, 1.0), false));
    std::printf("\n### Resuming from a lossy checkpoint vs an exact one\n\n");
    std::printf("Checkpoints taken at positions 512, 1536 and 3072 of a different text; the "
                "request continues 1, 16 or 128 prompt tokens past it, then greedy-decodes 32. "
                "KL(exact || lossy) of the next-token distribution, mean over the 3 "
                "positions.\n\n");
    std::printf("| checkpoint | MB | size | KL after 1 | after 16 | after 128 | worst rel "
                "logit error | top-1 same | greedy tokens matched of 32 (mean / worst) |\n");
    std::printf("| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n");
    for (std::size_t vi = 0; vi < kV; ++vi) {
        const Variant& v = variants[vi];
        const Acc& a = acc[vi];
        const auto [keep, replay] = masks(v);
        const double bytes =
            static_cast<double>(replay_bytes(c, keep, replay, v.replay_tokens, v.bf16));
        const double n = static_cast<double>(std::size(positions));
        double worst_rel = 0.0;
        for (double r : a.rel) worst_rel = std::max(worst_rel, r);
        std::printf("| %s | %.1f | %.0f%% | %.2e | %.2e | %.2e | %.1e | %d/%d | %.1f / %lld |\n",
                    v.name, bytes / 1e6, 100.0 * bytes / full, a.kl[0] / n, a.kl[1] / n,
                    a.kl[2] / n, worst_rel, a.top1, a.runs,
                    static_cast<double>(a.matched) / a.runs, static_cast<long long>(a.worst));
        std::fflush(stdout);
    }
}

}  // namespace bibbity
