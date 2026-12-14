// Sample normalized BF16-model inputs and simulate different weight group sizes.
// The activation group stays at 64 so only the weight rounding changes.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "model/forward.h"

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

struct ErrorStats {
    double norm = 0;
    double squared[4]{};
    int count = 0;
};

using Report = std::map<std::string, ErrorStats>;

void probe(ErrorStats& s, Bf16Matrix w, ConstTensorView inputs) {
    constexpr int sizes[] = {32, 64, 128};
    const auto k = w.cols;
    BIBBITY_CHECK(k % 128 == 0 && inputs.shape(1) == k, "unsupported probe width");
    std::vector<float> weight(k), rounded(k);
    std::array<std::vector<float>, 3> approx;
    for (auto& v : approx) v.resize(k);
    const auto samples = std::min<std::int64_t>(128, w.rows);
    for (int r = 0; r < samples; ++r) {
        const auto row = (2 * r + 1) * w.rows / (2 * samples);
        for (int j = 0; j < k; ++j) weight[j] = bf16_to_float(w.data[row * k + j]);
        for (int i = 0; i < 3; ++i) {
            for (int g = 0; g < k; g += sizes[i]) {
                float peak = 0;
                for (int j = g; j < g + sizes[i]; ++j) peak = std::max(peak, std::abs(weight[j]));
                const float scale = peak / 7;
                for (int j = g; j < g + sizes[i]; ++j) {
                    approx[i][j] = scale == 0 ? 0 : std::round(weight[j] / scale) * scale;
                }
            }
        }
        for (int t = 0; t < 8; ++t) {
            const float* x = inputs.row((2 * t + 1) * inputs.shape(0) / 16).data();
            for (int g = 0; g < k; g += 64) {
                float peak = 0;
                for (int j = g; j < g + 64; ++j) peak = std::max(peak, std::abs(x[j]));
                const float scale = peak / 127;
                for (int j = g; j < g + 64; ++j) {
                    rounded[j] = scale == 0 ? 0 : std::nearbyint(x[j] * (1 / scale)) * scale;
                }
            }
            double ref = 0, y[4]{};
            for (int j = 0; j < k; ++j) {
                ref += weight[j] * x[j];
                for (int i = 0; i < 3; ++i) y[i] += approx[i][j] * rounded[j];
                y[3] += weight[j] * rounded[j];
            }
            s.norm += ref * ref;
            ++s.count;
            for (int i = 0; i < 4; ++i) s.squared[i] += (y[i] - ref) * (y[i] - ref);
        }
    }
}

void calibrate(const ModelWeights& w, const ModelConfig& c, std::span<const std::int32_t> ids) {
    Report report;
    ModelState state = make_state(c, ids.size());
    Workspace ws = make_workspace(c, ids.size(), ids.size());
    Tensor logits({c.vocab});
    prefill(w, c, ids, state, ws, logits.view(), [&](std::string_view name, ConstTensorView x) {
        auto sample = [&](const char* label, const Weight& m) {
            probe(report[label], m.bf16(), x);
        };
        if (name == "final_norm") sample("head", w.embed);
        if (!name.starts_with("layer_")) return;
        const auto& l = w.layers.at(std::stoul(std::string(name.substr(6))));
        if (name.ends_with(".mlp_in")) {
            sample("ffn.gate", l.mlp.gate);
            sample("ffn.up", l.mlp.up);
        } else if (name.ends_with(".mixer_in")) {
            if (l.type == LayerType::Attention) {
                sample("attn.q", l.attn.q_proj);
                sample("attn.k", l.attn.k_proj);
                sample("attn.v", l.attn.v_proj);
            } else {
                sample("delta.qkv", l.delta.in_proj_qkv);
                sample("delta.z", l.delta.in_proj_z);
                sample("delta.a", l.delta.in_proj_a);
                sample("delta.b", l.delta.in_proj_b);
            }
        }
    });
    std::printf("relative L2 %%   samples   W32   W64   W128   A8 only\n");
    for (const auto& [name, s] : report) {
        std::printf("%-15s %6d", name.c_str(), s.count);
        for (double err : s.squared) std::printf(" %6.2f", 100 * std::sqrt(err / s.norm));
        std::puts("");
    }
}

// Teacher forcing gives every model the same history even after their argmaxes
// diverge. Split the evaluation text into four disjoint contiguous windows.
void evaluate(const ModelWeights& ref, ModelWeights& packed, const ModelWeights& fit,
              const ModelConfig& c,
              std::span<const std::int32_t> ids) {
    constexpr int windows = 4, prefix = 64, steps = 128;
    constexpr int length = prefix + steps;
    BIBBITY_CHECK(ids.size() >= windows * length, "evaluation needs 768 tokens");
    struct Score {
        double loss = 0, squared = 0;
        int same = 0;
    };
    Score scores[4]{};
    Workspace ws = make_workspace(c, prefix, length);
    Tensor baseline({c.vocab}), alternate({c.vocab});
    const auto table = ref.embed.bf16();
    Weight head = Weight::bf16(table.data, table.rows, table.cols);
    for (int i = 0; i < windows; ++i) {
        const auto seq = ids.subspan(i * ids.size() / windows, length);
        auto a = make_state(c, length);
        auto b = make_state(c, length);
        auto d = make_state(c, length);
        auto fitted = make_state(c, length);
        for (int t = 0; t < steps; ++t) {
            const auto input = t == 0 ? seq.first(prefix) : seq.subspan(prefix + t - 1, 1);
            const auto target = seq[prefix + t];
            auto score = [&](const ModelWeights& w, ModelState& state, int which) {
                auto& s = scores[which];
                auto logits = which == 0 ? baseline.view() : alternate.view();
                forward(w, c, input, state, ws, logits);
                const auto best = argmax(logits);
                s.same += best == argmax(baseline.view());
                const double peak = logits.data()[best];
                double sum = 0;
                for (int j = 0; j < c.vocab; ++j) {
                    sum += std::exp(logits.data()[j] - peak);
                    const double diff = static_cast<double>(logits.data()[j]) - baseline.data()[j];
                    s.squared += diff * diff;
                }
                s.loss += std::log(sum) + peak - logits.data()[target];
            };
            score(ref, a, 0);
            score(fit, fitted, 3);
            score(packed, b, 1);
            std::swap(head, packed.embed);
            score(packed, d, 2);
            std::swap(head, packed.embed);
        }
    }
    constexpr int n = windows * steps;
    const char* names[] = {"BF16", "W4A8", "W4A8 + BF16 tied table", "W4A8 fitted"};
    for (int i = 0; i < 4; ++i) {
        const auto& s = scores[i];
        std::printf("%s: perplexity %.3f, top-1 %d/%d, logit RMSE %.4f\n", names[i],
                    std::exp(s.loss / n), s.same, n,
                    std::sqrt(s.squared / n / static_cast<double>(c.vocab)));
    }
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

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) {
        std::fprintf(stderr, "usage: int4_quality <model_dir> <calibration_ids> [eval_ids]\n");
        return 1;
    }
    auto cfg = checked(load_config(argv[1]));
    auto st = checked(Safetensors::open(checked(find_checkpoint(argv[1]))));
    auto w = checked(load_weights(st, cfg));
    auto ids = read_ids(argv[2], cfg.vocab);
    if (ids.size() < 8) {
        std::fprintf(stderr, "need at least eight prompt tokens\n");
        return 1;
    }
    if (ids.size() > 256) ids.resize(256);
    calibrate(w, cfg, ids);
    if (argc == 4) {
        auto eval = read_ids(argv[3], cfg.vocab);
        if (eval.size() < 768) {
            std::fprintf(stderr, "evaluation needs 768 tokens\n");
            return 1;
        }
        auto packed = checked(load_weights(st, cfg, WeightFormat::W4A8));
        auto fit = checked(load_weights(st, cfg, WeightFormat::W4A8, Int4Scale::Fitted));
        evaluate(w, packed, fit, cfg, eval);
    }
}
