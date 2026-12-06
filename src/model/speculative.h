#pragma once
// Greedy speculative decoding with recurrent-state rollback.
//
// Each step: the next token g is certain (argmax of the current logits). A cheap draft guesses
// the k tokens after it (prompt lookup). The model checks [g, d1..dk] in one forward_verify
// pass, which gives exactly the logits k + 1 decode steps would. Drafts are accepted while
// they match the model's own argmax; with a accepted the model has absorbed k - a tokens too
// many, and the state is rolled back to the last accepted one.
//
// The KV cache rolls back by trimming its length. The DeltaNet state can't be trimmed: every
// token has been folded into it. Two ways back, both exact:
//   Recompute  snapshot the DeltaNet state before verifying (20.2 MB copy); on a rejection,
//              restore it and run the a + 1 kept tokens again
//   Replay     same snapshot; while verifying, log each token's recurrence inputs and pre-conv
//              row; on a rejection, restore and replay a + 1 tokens of the delta rule (no
//              projections, attention or FFN), then rebuild the conv state from the log
//
// Draft length: fixed (always up to max_draft), or adaptive. Adaptive picks the k that
// maximizes expected tokens per millisecond,
//   (1 + p + p^2 + ... + p^k) / (D + s k + snapshot + rollback (1 - p^k)),
// with p the chance a draft token is accepted, D a plain decode step and s the extra verify
// cost per draft token, all estimated online. k = 0 means a plain step. Even then the drafter's
// first guess is compared with the token that actually comes next (a free "shadow" draft), so
// p keeps updating and drafting resumes when the text starts repeating.
//
// Output is identical to greedy decoding, token for token, and so is the state
// (E2E.SpeculativeEqualsGreedy).

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "loader/config.h"
#include "model/forward.h"
#include "model/weights.h"
#include "sample/sampler.h"
#include "state/checkpoint.h"
#include "state/state.h"

namespace bibbity {

enum class Rollback { Recompute, Replay };
const char* rollback_name(Rollback r);

enum class DraftLength { Fixed, Adaptive };

// Prompt lookup: find the latest earlier occurrence of the context's last n tokens (n = 3,
// then 2, then 1) and propose up to max_k tokens that followed it. `out` is cleared first;
// empty if nothing matches.
void draft_prompt_lookup(std::span<const std::int32_t> context, std::int64_t max_k,
                         std::vector<std::int32_t>& out);

struct SpecStats {
    std::int64_t verifies = 0;     // steps that checked at least one draft
    std::int64_t plain_steps = 0;  // steps with no draft: an ordinary decode step
    std::int64_t drafted = 0;      // draft tokens checked
    std::int64_t accepted = 0;     // draft tokens accepted
    std::int64_t rollbacks = 0;    // verifies that rejected something
    std::int64_t shadows = 0;      // free guesses checked during plain steps
    std::int64_t shadow_hits = 0;
    double verify_ms = 0;
    double snapshot_ms = 0;
    double rollback_ms = 0;
    double total_ms = 0;  // generate() wall time
};

class SpeculativeDecoder {
  public:
    // max_draft: at most this many draft tokens per step (<= ops::kSmallBatchMax - 1).
    SpeculativeDecoder(const ModelWeights& w, const ModelConfig& c, std::int64_t max_context,
                       std::int64_t max_draft, Rollback rollback,
                       DraftLength length = DraftLength::Fixed);

    void prefill(std::span<const std::int32_t> prompt);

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

    // For callers that prefill the state themselves (ChatSession): the state, the workspace,
    // the logits generate() starts from, and the tokens the drafter searches (the state must
    // have absorbed all of them).
    ModelState& mutable_state() { return state_; }
    Workspace& workspace() { return ws_; }
    TensorView logits() { return logits_.view(); }
    const std::vector<std::int32_t>& context() const { return context_; }
    void set_context(std::span<const std::int32_t> tokens) {
        context_.assign(tokens.begin(), tokens.end());
    }

  private:
    void roll_back(std::span<const std::int32_t> chunk, std::int64_t keep);
    std::int64_t choose_k(std::int64_t cap) const;
    void observe(std::int64_t accepted, std::int64_t rejected);

    const ModelWeights& w_;
    const ModelConfig& c_;
    std::int64_t max_draft_;
    Rollback rollback_;
    DraftLength length_;
    // Adaptive estimates: acceptance chance per draft token, and costs in ms. 0 = not yet
    // measured (then s is taken as 0.3 D, the ratio measured on this machine).
    double p_ = 0.5;
    double step_ms_ = 0;
    double slope_ms_ = 0;
    double snapshot_ms_ = 0;
    double rollback_ms_ = 0;
    std::int32_t shadow_ = -1;  // pending shadow guess for the next token
    ModelState state_;
    Workspace ws_;
    Tensor logits_;    // [vocab]: prediction for the next position
    Tensor verify_;    // [max_draft + 1, vocab]
    Tensor redo_;      // [max_draft + 1, vocab]: Recompute's second pass
    StateCheckpoint snap_;
    std::int64_t snap_logged_ = 0;
    std::vector<std::int32_t> context_;  // prompt + generated tokens
    std::vector<std::int32_t> draft_;
    std::vector<std::int32_t> guess_;
    std::vector<std::int32_t> chunk_;
    std::vector<float> rc_;
    SpecStats stats_;
};

}  // namespace bibbity
