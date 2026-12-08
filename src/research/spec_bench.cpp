#include "research/spec_bench.h"

#include <chrono>
#include <cstdio>
#include <vector>

#include "model/forward.h"
#include "model/speculative.h"
#include "runtime/check.h"

namespace bibbity {

namespace {
constexpr std::int32_t kImEnd = 248046;  // <|im_end|>
}

void run_spec_bench(const ModelWeights& w, const ModelConfig& c,
                    std::span<const std::int32_t> prompt, std::int64_t max_new) {
    using Clock = std::chrono::steady_clock;
    const auto ctx = static_cast<std::int64_t>(prompt.size()) + max_new + 8;

    // Greedy: one-token decode steps, timed after the prefill.
    std::vector<std::int32_t> greedy;
    double greedy_ms = 0;
    {
        ModelState st = make_state(c, ctx);
        Workspace ws = make_workspace(c, kDefaultChunk, ctx);
        Tensor logits({c.vocab});
        forward(w, c, prompt, st, ws, logits.view());
        const auto t0 = Clock::now();
        while (static_cast<std::int64_t>(greedy.size()) < max_new) {
            greedy.push_back(argmax(logits.view()));
            if (greedy.back() == kImEnd || static_cast<std::int64_t>(greedy.size()) == max_new) {
                break;
            }
            const std::int32_t one[] = {greedy.back()};
            forward(w, c, one, st, ws, logits.view());
        }
        greedy_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }
    const auto n = static_cast<double>(greedy.size());
    const double greedy_tps = n / (greedy_ms / 1e3);
    std::printf("\n%zu-token prompt, %zu tokens generated. Greedy: %.1f tok/s (%.1f ms/token).\n\n",
                prompt.size(), greedy.size(), greedy_tps, greedy_ms / n);
    std::printf("| drafter | draft k | rollback | tok/s | speedup | accepted / drafted | tokens "
                "per verify | draft ms | verify ms | snapshot ms | rollback ms | same output |\n");
    std::printf("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n");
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
        {kLookup, 7, Rollback::Recompute, DraftLength::Fixed},
        {kLookup, 7, Rollback::Replay, DraftLength::Fixed},
        {kLookup, 7, Rollback::Replay, DraftLength::Adaptive},
        {Drafter::Mtp, 1, Rollback::Replay, DraftLength::Fixed},
        {Drafter::Mtp, 2, Rollback::Replay, DraftLength::Fixed},
        {Drafter::Mtp, 3, Rollback::Replay, DraftLength::Fixed},
        {Drafter::Mtp, 7, Rollback::Replay, DraftLength::Adaptive},
        {Drafter::Both, 7, Rollback::Replay, DraftLength::Adaptive},
        // The draft vocabulary: MTP k = 1 and Both adaptive at other cuts (full = 248320).
        {Drafter::Mtp, 1, Rollback::Replay, DraftLength::Fixed, 16384},
        {Drafter::Mtp, 1, Rollback::Replay, DraftLength::Fixed, 65536},
        {Drafter::Mtp, 1, Rollback::Replay, DraftLength::Fixed, c.vocab},
        {Drafter::Both, 7, Rollback::Replay, DraftLength::Adaptive, 16384},
        {Drafter::Both, 7, Rollback::Replay, DraftLength::Adaptive, 65536},
        {Drafter::Both, 7, Rollback::Replay, DraftLength::Adaptive, c.vocab},
    };
    for (const Run& run : runs) {
        if (run.drafter != kLookup && !w.mtp) continue;
        {
            const std::int64_t k = run.k;
            const Rollback rb = run.rb;
            SpeculativeDecoder spec(w, c, ctx, k, rb, run.len, run.drafter);
            spec.set_draft_vocab(run.vocab);
            spec.prefill(prompt);
            const std::vector<std::int32_t> got = spec.generate(max_new, kImEnd);
            const SpecStats& s = spec.stats();
            const double tps = static_cast<double>(got.size()) / (s.total_ms / 1e3);
            const double v = s.verifies > 0 ? static_cast<double>(s.verifies) : 1.0;
            const double r = s.rollbacks > 0 ? static_cast<double>(s.rollbacks) : 1.0;
            char kname[32];
            const char* fmt = run.len == DraftLength::Adaptive ? "adaptive <= %lld" : "%lld";
            std::snprintf(kname, sizeof(kname), fmt, static_cast<long long>(k));
            char dname[32];
            if (run.drafter == kLookup) {
                std::snprintf(dname, sizeof(dname), "lookup");
            } else {
                std::snprintf(dname, sizeof(dname), "%s %lldK", drafter_name(run.drafter),
                              static_cast<long long>((run.vocab + 1023) / 1024));
            }
            std::printf("| %s | %s | %s | %.1f | %.2fx | %lld / %lld (%.0f%%) | %.2f | %.2f | "
                        "%.1f | %.2f | %.2f | %s |\n",
                        dname, kname, rollback_name(rb), tps, tps / greedy_tps,
                        static_cast<long long>(s.accepted), static_cast<long long>(s.drafted),
                        s.drafted > 0 ? 100.0 * static_cast<double>(s.accepted) /
                                            static_cast<double>(s.drafted)
                                      : 0.0,
                        1.0 + static_cast<double>(s.accepted) / v, s.draft_ms / v, s.verify_ms / v,
                        s.snapshot_ms / v, s.rollback_ms / r, got == greedy ? "yes" : "NO");
            std::fflush(stdout);
        }
    }
    std::printf("\nPer verify (mean): draft = the MTP block catching up and guessing k tokens "
                "(prompt lookup is free); verify = one forward over g + k drafts; snapshot = "
                "copying the 20.2 MB DeltaNet state; rollback = per rejection.\n");
}

}  // namespace bibbity
