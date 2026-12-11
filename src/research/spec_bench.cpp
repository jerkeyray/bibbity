#include "research/spec_bench.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

#include "model/forward.h"
#include "model/speculative.h"
#include "runtime/check.h"

namespace bibbity {

namespace {

constexpr std::int32_t kImEnd = 248046;  // <|im_end|>
constexpr double kCeilingGBs = 129.0;    // measured all-core read bandwidth (machine-profile.md)

using Clock = std::chrono::steady_clock;

// Weight bytes one decode step reads: every layer's matrices and the output layer.
double decode_bytes(const ModelWeights& w) {
    double bytes = static_cast<double>(w.embed.bytes());
    for (const LayerWeights& l : w.layers) {
        bytes += static_cast<double>(l.mlp.gate.bytes() + l.mlp.up.bytes() + l.mlp.down.bytes());
        if (l.type == LayerType::Attention) {
            bytes += static_cast<double>(l.attn.q_proj.bytes() + l.attn.k_proj.bytes() +
                                         l.attn.v_proj.bytes() + l.attn.o_proj.bytes());
        } else {
            bytes += static_cast<double>(l.delta.in_proj_qkv.bytes() + l.delta.in_proj_z.bytes() +
                                         l.delta.in_proj_a.bytes() + l.delta.in_proj_b.bytes() +
                                         l.delta.out_proj.bytes());
        }
    }
    return bytes;
}

struct Greedy {
    std::vector<std::int32_t> tokens;
    double tps = 0;
};

// Prefill, then one-token steps, timed after the prefill.
Greedy run_greedy(const ModelWeights& w, const ModelConfig& c,
                  std::span<const std::int32_t> prompt, std::int64_t max_new, std::int64_t ctx) {
    ModelState st = make_state(c, ctx);
    Workspace ws = make_workspace(c, kDefaultChunk, ctx);
    Tensor logits({c.vocab});
    prefill(w, c, prompt, st, ws, logits.view());
    Greedy g;
    const auto t0 = Clock::now();
    while (static_cast<std::int64_t>(g.tokens.size()) < max_new) {
        g.tokens.push_back(argmax(logits.view()));
        if (g.tokens.back() == kImEnd ||
            static_cast<std::int64_t>(g.tokens.size()) == max_new) {
            break;
        }
        const std::int32_t one[] = {g.tokens.back()};
        forward(w, c, one, st, ws, logits.view());
    }
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    g.tps = static_cast<double>(g.tokens.size()) / (ms / 1e3);
    return g;
}

}  // namespace

void run_spec_bench(const ModelWeights& w, const ModelConfig& c,
                    std::span<const std::int32_t> prompt, std::int64_t max_new, int reps) {
    BIBBITY_CHECK(reps >= 1, "run_spec_bench: reps must be >= 1");
    const auto ctx = static_cast<std::int64_t>(prompt.size()) + max_new + 8;

    const Greedy ref = run_greedy(w, c, prompt, max_new, ctx);
    const double gb = decode_bytes(w) / 1e9;
    std::printf("\n%zu-token prompt, %zu tokens generated. Greedy: %.1f tok/s (%.1f ms/token), "
                "%.2f GB per step = %.0f GB/s, %.0f%% of %.0f GB/s. Each row: %d run%s, greedy "
                "timed before each.\n\n",
                prompt.size(), ref.tokens.size(), ref.tps, 1e3 / ref.tps, gb, gb * ref.tps,
                100 * gb * ref.tps / kCeilingGBs, kCeilingGBs, reps, reps > 1 ? "s" : "");
    std::printf("| drafter | draft k | rollback | speedup (median) | range | best tok/s | "
                "accepted / drafted | tokens per step | draft ms | verify ms | snapshot ms | "
                "rollback ms | same output |\n");
    std::printf("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | "
                "--- |\n");
    struct Run {
        Drafter drafter;
        std::int64_t k;
        Rollback rb;
        DraftLength len;
        std::int64_t vocab = kDefaultDraftVocab;  // ids the MTP draft scores
    };
    constexpr Drafter kLookup = Drafter::PromptLookup;
    const Run runs[] = {
        {kLookup, 3, Rollback::Recompute, DraftLength::Fixed},
        {kLookup, 3, Rollback::Replay, DraftLength::Fixed},
        {kLookup, 7, Rollback::Replay, DraftLength::Adaptive},
        {Drafter::Mtp, 1, Rollback::Replay, DraftLength::Fixed, c.vocab},
        {Drafter::Mtp, 1, Rollback::Replay, DraftLength::Fixed},
        {Drafter::Mtp, 2, Rollback::Replay, DraftLength::Fixed},
        {Drafter::Mtp, 7, Rollback::Replay, DraftLength::Adaptive},
        {Drafter::Both, 7, Rollback::Replay, DraftLength::Adaptive, c.vocab},
        {Drafter::Both, 7, Rollback::Replay, DraftLength::Adaptive},
    };
    for (const Run& run : runs) {
        if (run.drafter != kLookup && !w.mtp) continue;
        std::vector<double> speedups;
        double best_tps = 0;
        bool same = true;
        SpecStats s;  // of the last rep
        std::size_t generated = 0;
        for (int r = 0; r < reps; ++r) {
            const Greedy g = run_greedy(w, c, prompt, max_new, ctx);
            SpeculativeDecoder spec(w, c, ctx, run.k, run.rb, run.len, run.drafter);
            spec.set_draft_vocab(run.vocab);
            spec.prefill(prompt);
            const std::vector<std::int32_t> got = spec.generate(max_new, kImEnd);
            s = spec.stats();
            generated = got.size();
            const double tps = static_cast<double>(got.size()) / (s.total_ms / 1e3);
            speedups.push_back(tps / g.tps);
            best_tps = std::max(best_tps, tps);
            same = same && got == ref.tokens && g.tokens == ref.tokens;
        }
        std::sort(speedups.begin(), speedups.end());
        const double median = speedups[speedups.size() / 2];

        char dname[32];
        if (run.drafter == kLookup) {
            std::snprintf(dname, sizeof(dname), "lookup");
        } else {
            std::snprintf(dname, sizeof(dname), "%s %s", drafter_name(run.drafter),
                          run.vocab >= c.vocab ? "full" : "32K");
        }
        char kname[32];
        const char* fmt = run.len == DraftLength::Adaptive ? "adaptive <= %lld" : "%lld";
        std::snprintf(kname, sizeof(kname), fmt, static_cast<long long>(run.k));
        const double v = s.verifies > 0 ? static_cast<double>(s.verifies) : 1.0;
        const double rb = s.rollbacks > 0 ? static_cast<double>(s.rollbacks) : 1.0;
        std::printf("| %s | %s | %s | %.2fx | %.2f–%.2fx | %.1f | %lld / %lld (%.0f%%) | %.2f | "
                    "%.2f | %.1f | %.2f | %.2f | %s |\n",
                    dname, kname, rollback_name(run.rb), median, speedups.front(),
                    speedups.back(), best_tps, static_cast<long long>(s.accepted),
                    static_cast<long long>(s.drafted),
                    s.drafted > 0 ? 100.0 * static_cast<double>(s.accepted) /
                                        static_cast<double>(s.drafted)
                                  : 0.0,
                    static_cast<double>(generated) /
                        std::max(1.0, v + static_cast<double>(s.plain_steps)),
                    s.draft_ms / v, s.verify_ms / v, s.snapshot_ms / v, s.rollback_ms / rb,
                    same ? "yes" : "NO");
        std::fflush(stdout);
    }
    std::printf("\nSpeedup: speculative tok/s over the greedy run just before it. Accepted, "
                "tokens per step and times are from the last run. Tokens per step = tokens / "
                "(verifies + plain steps). Per verify (mean): draft = the MTP block catching up "
                "and guessing (prompt lookup is free); verify = one forward over g + k drafts; "
                "snapshot = copying the 20.2 MB DeltaNet state; rollback = per rejection.\n");
}

}  // namespace bibbity
