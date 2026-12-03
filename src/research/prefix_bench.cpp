#include "research/prefix_bench.h"

#include <chrono>
#include <cstdio>

#include "model/forward.h"
#include "model/prefix_prefill.h"
#include "runtime/check.h"
#include "state/prefix_cache.h"
#include "state/state.h"

namespace bibbity {

namespace {

std::vector<std::int32_t> cut(const std::vector<std::int32_t>& t, std::size_t a, std::size_t b) {
    BIBBITY_CHECK(b <= t.size(), "make_workloads: token sequence too short");
    return {t.begin() + static_cast<std::ptrdiff_t>(a), t.begin() + static_cast<std::ptrdiff_t>(b)};
}

std::vector<std::int32_t> join(std::vector<std::int32_t> a, const std::vector<std::int32_t>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

struct Policy {
    const char* name;
    bool use_cache;
    CheckpointPolicy p;
};

const Policy kPolicies[] = {
    {"no cache", false, {}},          {"end only", true, {0, true}},
    {"every 64", true, {64, false}},  {"every 128", true, {128, false}},
    {"every 256", true, {256, false}}, {"every 512", true, {512, false}},
    {"every 1024", true, {1024, false}}, {"every 256 + end", true, {256, true}},
    {"branch only", true, {0, false, true}}, {"end + branch", true, {0, true, true}},
};

}  // namespace

std::vector<Workload> make_workloads(const std::vector<std::int32_t>& text) {
    std::vector<Workload> ws;

    Workload shared{"shared-system",
                    "12 requests: the same 500-token system prompt + a different 96-token message",
                    {}};
    const auto system = cut(text, 0, 500);
    for (std::size_t i = 0; i < 12; ++i) {
        shared.requests.push_back(join(system, cut(text, 600 + 96 * i, 600 + 96 * (i + 1))));
    }
    ws.push_back(std::move(shared));

    Workload fewshot{"few-shot",
                     "12 requests: the same 1,000-token template + a different 48-token question",
                     {}};
    const auto tmpl = cut(text, 0, 1000);
    for (std::size_t i = 0; i < 12; ++i) {
        fewshot.requests.push_back(join(tmpl, cut(text, 1100 + 48 * i, 1100 + 48 * (i + 1))));
    }
    ws.push_back(std::move(fewshot));

    Workload multi{"multi-turn",
                   "6 turns: each prompt is the previous one + 400 tokens (400 to 2,400)", {}};
    for (std::size_t k = 1; k <= 6; ++k) multi.requests.push_back(cut(text, 0, 400 * k));
    ws.push_back(std::move(multi));
    return ws;
}

void run_prefix_bench(const ModelWeights& w, const ModelConfig& c,
                      const std::vector<Workload>& workloads) {
    using Clock = std::chrono::steady_clock;
    for (const Workload& wl : workloads) {
        std::int64_t max_len = 0;
        std::int64_t total = 0;
        for (const auto& r : wl.requests) {
            max_len = std::max<std::int64_t>(max_len, static_cast<std::int64_t>(r.size()));
            total += static_cast<std::int64_t>(r.size());
        }
        std::printf("\n### %s\n%s. %lld prompt tokens in all.\n\n", wl.name.c_str(),
                    wl.what.c_str(), static_cast<long long>(total));
        std::printf("| policy | tokens computed | reused | wasted | checkpoints | KV MB "
                    "| checkpoint MB | saved tokens per MB | prefill s |\n");
        std::printf("| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n");
        Workspace ws = make_workspace(c, kDefaultChunk, max_len);
        Tensor logits({c.vocab});
        for (const Policy& pol : kPolicies) {
            PrefixCache cache(c);
            std::int64_t computed = 0;
            std::int64_t reused = 0;
            std::int64_t wasted = 0;
            const auto t0 = Clock::now();
            for (const auto& r : wl.requests) {
                ModelState st = make_state(c, max_len);
                const PrefillStats s = prefill_with_cache(w, c, pol.use_cache ? &cache : nullptr,
                                                          pol.p, r, st, ws, logits.view());
                computed += s.computed;
                reused += s.resumed;
                wasted += s.matched - s.resumed;
            }
            const double secs = std::chrono::duration<double>(Clock::now() - t0).count();
            const double mb = static_cast<double>(cache.bytes()) / 1e6;
            char per_mb[32] = "—";
            if (mb > 0) {
                std::snprintf(per_mb, sizeof(per_mb), "%.1f", static_cast<double>(reused) / mb);
            }
            std::printf("| %s | %lld (%.0f%%) | %lld | %lld | %lld | %.1f | %.1f | %s | %.1f |\n",
                        pol.name, static_cast<long long>(computed),
                        100.0 * static_cast<double>(computed) / static_cast<double>(total),
                        static_cast<long long>(reused), static_cast<long long>(wasted),
                        static_cast<long long>(cache.checkpoints()),
                        static_cast<double>(cache.kv_bytes()) / 1e6,
                        static_cast<double>(cache.checkpoint_bytes()) / 1e6, per_mb, secs);
            std::fflush(stdout);
        }
    }
}

}  // namespace bibbity
