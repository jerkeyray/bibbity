#pragma once
// Greedy speculative decoding with recurrent-state rollback.
//
// Each step: the next token g is certain (argmax of the current logits). A cheap draft guesses
// the k tokens after it. The model checks [g, d1..dk] in one forward_verify
// pass, which gives exactly the logits k + 1 decode steps would. Drafts are accepted while
// they match the model's own argmax. The state is rolled back to the portion of the verified
// prefix that greedy decoding would absorb, leaving the token that ends generation unabsorbed.
//
// The KV cache rolls back by trimming its length. The DeltaNet state can't be trimmed: every
// token has been folded into it. Two ways back, both exact:
//   Recompute  snapshot the DeltaNet state before verifying (20.2 MB copy); on a rejection,
//              restore it and run the a + 1 kept tokens again
//   Replay     same snapshot; while verifying, log each token's recurrence inputs and pre-conv
//              row; on a rejection, restore and replay a + 1 tokens of the delta rule (no
//              projections, attention or FFN), then rebuild the conv state from the log
//
// Drafts come from one of two places, or both:
//   PromptLookup  copy what followed the latest earlier occurrence of the last few tokens; free,
//                 but only finds anything when the text repeats
//   Mtp           the checkpoint's MTP block (model/mtp.h): one attention layer that reads the
//                 main model's last hidden state and guesses the token after next, chained for
//                 longer drafts; always has a guess, costs a layer plus the output layer per token
//   Both          whichever the cost model below expects to give more tokens per millisecond
//                 (prompt lookup only when it finds a match); fixed length: lookup when it
//                 finds a match, the MTP block otherwise
//
// The MTP block has its own KV cache, one row per position: row i pairs the main model's hidden
// state at i with token i + 1. A row can only be made once token i + 1 is certain, so the newest
// positions' hidden rows wait in a pending buffer and go through the block in one batch when the
// next draft needs them. Chained draft rows (built from the block's own output, not the main
// model's) are dropped right after drafting; after a verify, the accepted positions' hidden rows
// (forward_verify returns them) join the pending buffer, and rejected tokens never reach the
// block at all.
//
// Draft length: fixed (always up to max_draft), or adaptive. Adaptive picks the k that
// maximizes expected tokens per millisecond,
//   (1 + P_1 + P_2 + ... + P_k) / (D + (s + c) k + snapshot + rollback (1 - P_k)),
// where P_i = p_1 p_2 ... p_i is the chance the first i draft tokens are all accepted, p_i the
// chance draft token i is accepted given the ones before it were, D a plain decode step, s the
// extra verify cost per draft token and c the cost of drafting one (0 for prompt lookup), all
// estimated online, the p_i separately per drafter. Per depth because acceptance isn't the
// same at every depth: a chained MTP draft gets worse the further it guesses, a prompt-lookup
// match that holds for one token tends to keep holding. k = 0 means a plain step. Even then
// prompt lookup's first guess is compared with the token that actually comes next (a free
// "shadow" draft), so p keeps updating and drafting resumes when the text starts repeating.
// The MTP block has no free guess, so when it's off it gets a one-token probe every few plain
// steps instead.
//
// Output is identical to greedy decoding, token for token, and so is the state
// (E2E.SpeculativeEqualsGreedy).

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "loader/config.h"
#include "model/forward.h"
#include "model/weights.h"
#include "ops/ops.h"
#include "sample/sampler.h"
#include "state/checkpoint.h"
#include "state/state.h"

namespace bibbity {

enum class Rollback { Recompute, Replay };
const char* rollback_name(Rollback r);

enum class DraftLength { Fixed, Adaptive };

enum class Drafter { PromptLookup, Mtp, Both };
const char* drafter_name(Drafter d);

// Token ids the MTP draft scores by default: the first 32K (plus the end-of-turn token). See
// mtp_draft_token in model/mtp.h; verification always uses the full vocabulary.
inline constexpr std::int64_t kDefaultDraftVocab = 32768;

// Prompt lookup: find the latest earlier occurrence of the context's last n tokens (n = 3,
// then 2, then 1) and propose up to max_k tokens that followed it. `out` is cleared first;
// empty if nothing matches.
void draft_prompt_lookup(std::span<const std::int32_t> context, std::int64_t max_k,
                         std::vector<std::int32_t>& out);

struct SpecStats {
    std::int64_t verifies = 0;     // steps that checked at least one draft
    std::int64_t plain_steps = 0;  // steps with no draft: an ordinary decode step
    std::int64_t drafted = 0;      // draft tokens checked
    std::int64_t accepted = 0;     // matching draft prefix before applying the stopping boundary
    std::int64_t rollbacks = 0;    // verifies that trimmed the absorbed state
    std::int64_t shadows = 0;      // free guesses checked during plain steps
    std::int64_t shadow_hits = 0;
    std::int64_t mtp_drafted = 0;  // of drafted / accepted: the MTP block's share
    std::int64_t mtp_accepted = 0;
    double draft_ms = 0;  // MTP drafting, including catching its cache up
    double verify_ms = 0;
    double snapshot_ms = 0;
    double rollback_ms = 0;
    double total_ms = 0;  // generate() wall time
};

class SpeculativeDecoder {
  public:
    // max_draft: at most this many draft tokens per step (<= ops::kSmallBatchMax - 1).
    // Drafter::Mtp and Drafter::Both need the checkpoint's MTP block (w.mtp).
    SpeculativeDecoder(const ModelWeights& w, const ModelConfig& c, std::int64_t max_context,
                       std::int64_t max_draft, Rollback rollback,
                       DraftLength length = DraftLength::Fixed,
                       Drafter drafter = Drafter::PromptLookup);

    // Start over with `prompt`: reset(), then absorb(prompt).
    void prefill(std::span<const std::int32_t> prompt);

    // Run more tokens through the model after what it has absorbed (dropping a generated token
    // it hadn't absorbed yet), keeping the MTP block's cache in step. logits() becomes the
    // prediction after the last one.
    void absorb(std::span<const std::int32_t> ids);

    // Forget everything.
    void reset();

    // One saved position to come back to (ChatSession keeps the start of the last reply): the
    // DeltaNet state, and for the MTP block its cache length and the pending hidden row.
    // rewind_to_mark() returns to it; the KV caches are trimmed, so only positions before the
    // mark must be unchanged since. logits() is not restored: absorb() something next.
    void save_mark();
    void rewind_to_mark();

    // How many token ids (the lowest ones) the MTP draft scores, plus generate()'s eos;
    // >= vocab means all of them. Only changes the drafts, never the output.
    void set_draft_vocab(std::int64_t n) { draft_vocab_ = std::min(n, c_.vocab); }
    std::int64_t draft_vocab() const { return draft_vocab_; }
    std::int64_t mark_pos() const { return mark_pos_; }  // -1: no mark

    // Greedy-decode up to max_new tokens (stops after eos), drafting as it goes. on_token, if
    // set, is called with each token as soon as it's certain (for streaming).
    std::vector<std::int32_t> generate(std::int64_t max_new, std::int32_t eos,
                                       const std::function<void(std::int32_t)>& on_token = {});

    // Plain decode steps with a sampler instead (speculation only applies to greedy).
    std::vector<std::int32_t> generate_sampled(
        std::int64_t max_new, std::int32_t eos, Sampler& sampler,
        const std::function<void(std::int32_t)>& on_token = {});

    const ModelState& state() const { return state_; }
    const SpecStats& stats() const { return stats_; }

    // The tokens absorbed so far (plus, after generate(), its last token, which isn't).
    const std::vector<std::int32_t>& context() const { return context_; }
    ConstTensorView logits() const { return logits_.view(); }

    // The MTP block's cache, and how many positions still wait in the pending buffer (always
    // cache length + pending = positions absorbed). For tests.
    const KVCache& mtp_cache() const { return mtp_kv_; }
    std::int64_t mtp_pending() const { return pend_n_; }

  private:
    bool uses_mtp() const { return drafter_ != Drafter::PromptLookup; }
    void roll_back(std::span<const std::int32_t> chunk, std::int64_t keep);
    using DepthP = std::array<double, ops::kSmallBatchMax>;  // p_i for depths 1..max_draft
    struct Choice {
        std::int64_t k = 0;
        double rate = 0;  // expected tokens per ms with that k
    };
    Choice choose_k(std::int64_t cap, const DepthP& p, double draft_ms) const;
    static void observe(DepthP& p, std::int64_t accepted, bool rejected);
    void push_pending(ConstTensorView rows);
    void flush_pending();
    void mtp_rows(ConstTensorView hidden, std::span<const std::int32_t> next, TensorView out);
    double draft_mtp(std::int64_t k, std::int32_t eos, std::vector<std::int32_t>& out);

    const ModelWeights& w_;
    const ModelConfig& c_;
    std::int64_t max_draft_;
    Rollback rollback_;
    DraftLength length_;
    Drafter drafter_;
    // Adaptive estimates: acceptance chance per draft token for each drafter, and costs in ms.
    // 0 = not yet measured (then s is taken as 0.3 D, the ratio measured on this machine).
    DepthP p_lookup_;
    DepthP p_mtp_;
    double mtp_ms_ = 0;  // c for the MTP block: guessing time per draft token
    std::int64_t since_probe_ = 0;
    double step_ms_ = 0;
    double slope_ms_ = 0;
    double snapshot_ms_ = 0;
    double rollback_ms_ = 0;
    std::int32_t shadow_ = -1;  // pending prompt-lookup guess for the next token
    ModelState state_;
    Workspace ws_;
    Tensor logits_;    // [vocab]: prediction for the next position
    Tensor verify_;    // [max_draft + 1, vocab]
    Tensor redo_;      // [max_draft + 1, vocab]: Recompute's second pass
    StateCheckpoint snap_;
    std::int64_t snap_logged_ = 0;
    // The MTP block: its cache, the pending hidden rows (positions mtp_kv_.len onward), its
    // output rows, two one-row buffers a chained draft alternates between, and its logits.
    KVCache mtp_kv_;
    Tensor pend_;  // [kPendingRows, hidden]
    std::int64_t pend_n_ = 0;
    Tensor mtp_out_;    // [kPendingRows, hidden]
    Tensor chain_;      // [2, hidden]
    Tensor mtp_head_;   // [vocab + 1]: the draft's logits
    std::int64_t draft_vocab_ = 0;
    Tensor verify_h_;   // [max_draft + 1, hidden]: verify's final-norm rows
    // The mark: DeltaNet state and position, MTP cache length and pending row.
    StateCheckpoint mark_;
    std::int64_t mark_pos_ = -1;
    std::int64_t mark_mtp_len_ = 0;
    Tensor mark_row_;  // [1, hidden]
    std::vector<std::int32_t> context_;  // prompt + generated tokens
    std::vector<std::int32_t> draft_;
    std::vector<std::int32_t> guess_;
    std::vector<std::int32_t> chunk_;
    // DeltaNet layers and per-(layer, head) scratch for the replay dispatch.
    std::vector<std::size_t> replay_layers_;
    Tensor replay_recall_;
    SpecStats stats_;
};

}  // namespace bibbity
