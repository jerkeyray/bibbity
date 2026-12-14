// Where does quantized prefill go? Times every main-model projection at one prefill
// chunk (random activations) and a whole-prompt prefill, for BF16 and fitted W4A8.
#include <pthread/qos.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "model/forward.h"
#include "ops/ops.h"
#include "runtime/trace.h"
#include "sample/rng.h"

namespace {

using namespace bibbity;
using Clock = std::chrono::steady_clock;

template <class T>
T checked(Result<T> result) {
    if (!result) {
        std::fprintf(stderr, "%s\n", result.error().c_str());
        std::exit(1);
    }
    return std::move(result).value();
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

std::vector<const Weight*> projections(const ModelWeights& w) {
    std::vector<const Weight*> out;
    for (const auto& l : w.layers) {
        if (l.type == LayerType::DeltaNet) {
            for (const auto* p : {&l.delta.in_proj_qkv, &l.delta.in_proj_z, &l.delta.in_proj_a,
                                  &l.delta.in_proj_b, &l.delta.out_proj}) {
                out.push_back(p);
            }
        } else {
            for (const auto* p : {&l.attn.q_proj, &l.attn.k_proj, &l.attn.v_proj, &l.attn.o_proj}) {
                out.push_back(p);
            }
        }
        for (const auto* p : {&l.mlp.gate, &l.mlp.up, &l.mlp.down}) out.push_back(p);
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: int4_prefill <model_dir> [chunk] [prompt]\n");
        return 1;
    }
    const std::int64_t chunk = argc > 2 ? std::atoll(argv[2]) : kDefaultChunk;
    const std::int64_t prompt = argc > 3 ? std::atoll(argv[3]) : 1024;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    const auto cfg = checked(load_config(argv[1]));
    const auto st = checked(Safetensors::open(checked(find_checkpoint(argv[1]))));
    const ModelWeights models[2] = {
        checked(load_weights(st, cfg)),
        checked(load_weights(st, cfg, WeightFormat::W4A8, Int4Scale::Fitted)),
    };
    const char* names[2] = {"BF16", "W4A8"};

    // 1. Projections only, one chunk, prefill dispatch.
    Rng rng(7);
    std::int64_t widest = 0;
    for (const auto* p : projections(models[0])) {
        widest = std::max({widest, p->rows(), p->cols()});
    }
    Tensor x({chunk, widest}), y({chunk, widest});
    for (std::int64_t i = 0; i < x.numel(); ++i) {
        x.data()[i] = static_cast<float>(rng.uniform() * 2 - 1);
    }
    double macs = 0;
    for (const auto* p : projections(models[0])) macs += static_cast<double>(p->rows() * p->cols());
    macs *= static_cast<double>(chunk);
    const ops::LinearScope scope(ops::LinearScope::Mode::Prefill);
    double proj_ms[2];
    for (int f = 0; f < 2; ++f) {
        const auto list = projections(models[f]);
        std::vector<double> t;
        for (int rep = -1; rep < 7; ++rep) {
            const auto start = Clock::now();
            for (const auto* p : list) {
                const TensorView in(x.data(), 2, {chunk, p->cols()}, {p->cols(), 1});
                const TensorView out(y.data(), 2, {chunk, p->rows()}, {p->rows(), 1});
                ops::linear(in, *p, out);
            }
            const std::chrono::duration<double, std::milli> ms = Clock::now() - start;
            if (rep >= 0) t.push_back(ms.count());
        }
        proj_ms[f] = median(t);
        std::printf("%s projections, %lld-token chunk: %.1f ms "
                    "(%.0f tok/s if nothing else, %.0f GMAC/s)\n",
                    names[f], static_cast<long long>(chunk), proj_ms[f],
                    static_cast<double>(chunk) / proj_ms[f] * 1e3, macs / proj_ms[f] / 1e6);
    }

    // 2. Whole prefill on a fixed prompt.
    std::vector<std::int32_t> ids(static_cast<std::size_t>(prompt));
    for (auto& id : ids) id = static_cast<std::int32_t>(rng.uniform() * 50000) + 1000;
    Tensor logits({cfg.vocab});
    for (int f = 0; f < 2; ++f) {
        auto ws = make_workspace(cfg, kDefaultChunk, prompt);
        std::vector<double> t;
        for (int rep = -1; rep < 5; ++rep) {
            auto state = make_state(cfg, prompt);
            const auto start = Clock::now();
            prefill(models[f], cfg, ids, state, ws, logits.view());
            const std::chrono::duration<double, std::milli> ms = Clock::now() - start;
            if (rep >= 0) t.push_back(ms.count());
        }
        const double total = median(t);
        const double proj = proj_ms[f] * static_cast<double>(prompt) / static_cast<double>(chunk);
        {
            auto state = make_state(cfg, prompt);
            trace().clear();
            trace().enable(true);
            prefill(models[f], cfg, ids, state, ws, logits.view());
            trace().enable(false);
            auto e = trace().entries();
            std::sort(e.begin(), e.end(), [](auto& a, auto& b) { return a.ns > b.ns; });
            for (const auto& op : e) {
                std::printf("  %-16.*s %8.1f ms\n", static_cast<int>(op.name.size()),
                            op.name.data(),
                            static_cast<double>(op.ns) / 1e6);
            }
        }
        std::printf("%s prefill %lld tokens: %.1f ms (%.0f tok/s); "
                    "projections ~%.1f ms (%.0f%%), rest ~%.1f ms\n",
                    names[f], static_cast<long long>(prompt), total,
                    static_cast<double>(prompt) / total * 1e3, proj, 100 * proj / total,
                    total - proj);
    }
}
