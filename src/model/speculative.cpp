#include "model/speculative.h"

#include <algorithm>
#include <chrono>
#include <cstring>

#include "layers/delta_rule.h"
#include "model/mtp.h"
#include "ops/ops.h"
#include "runtime/check.h"
#include "sched/thread_pool.h"

namespace bibbity {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

}  // namespace

const char* rollback_name(Rollback r) {
    return r == Rollback::Recompute ? "recompute" : "replay";
}

void draft_prompt_lookup(std::span<const std::int32_t> context, std::int64_t max_k,
                         std::vector<std::int32_t>& out) {
    out.clear();
    const auto n = static_cast<std::int64_t>(context.size());
    if (max_k <= 0) return;
    for (std::int64_t ng = 3; ng >= 1; --ng) {
        if (n <= ng) continue;
        const std::int32_t* key = context.data() + (n - ng);
        // Latest occurrence that ends before the last token, so something follows it.
        for (std::int64_t i = n - ng - 1; i >= 0; --i) {
            if (!std::equal(key, key + ng, context.data() + i)) continue;
            const std::int64_t start = i + ng;
            const std::int64_t take = std::min(max_k, n - start);
            out.assign(context.begin() + start, context.begin() + start + take);
            return;
        }
    }
}

const char* drafter_name(Drafter d) {
    switch (d) {
    case Drafter::PromptLookup:
        return "lookup";
    case Drafter::Mtp:
        return "mtp";
    case Drafter::Both:
        return "both";
    }
    return "?";
}

namespace {
// Pending hidden rows the MTP block can hold before they're pushed through it. Two prefill
// chunks: a full chunk always fits after a flush, which keeps one row.
constexpr std::int64_t kPendingRows = 2 * kDefaultChunk;
constexpr double kAlphaP = 0.2;     // EMA weight of each accept/reject observation
constexpr double kAlphaCost = 0.1;  // EMA weight of each timing
constexpr std::int64_t kProbeEvery = 16;  // plain steps between MTP probes when it's off
// Up to this many rows go through the MTP block in small-batch pieces; more take the GEMM.
// A 2..8-row GEMM costs about as much as a 256-row one (~3 ms on bf16 weights), the
// small-batch GEMV ~0.5 ms per 8 rows.
constexpr std::int64_t kSmallRowsMax = 4 * ops::kSmallBatchMax;

void ema(double& v, double x, double alpha) { v = v == 0 ? x : v + alpha * (x - v); }

void trim_kv(ModelState& s, std::int64_t pos) {
    for (KVCache& kv : s.kv) {
        if (!kv.k.empty()) kv.len = pos;
    }
}
}  // namespace

SpeculativeDecoder::SpeculativeDecoder(const ModelWeights& w, const ModelConfig& c,
                                       std::int64_t max_context, std::int64_t max_draft,
                                       Rollback rollback, DraftLength length, Drafter drafter)
    : w_(w),
      c_(c),
      max_draft_(max_draft),
      rollback_(rollback),
      length_(length),
      drafter_(drafter),
      state_(make_state(c, max_context)),
      ws_(make_workspace(c, kDefaultChunk, max_context)),
      logits_({c.vocab}),
      verify_({max_draft + 1, c.vocab}) {
    BIBBITY_CHECK(max_draft >= 1 && max_draft + 1 <= ops::kSmallBatchMax,
                  "SpeculativeDecoder: max_draft must be 1 to kSmallBatchMax - 1");
    if (rollback_ == Rollback::Replay) {
        enable_recurrence_log(state_, max_draft + 1);
        for (std::size_t l = 0; l < state_.delta.size(); ++l) {
            if (!state_.delta[l].s.empty()) replay_layers_.push_back(l);
        }
        if (!replay_layers_.empty()) {
            const auto n = static_cast<std::int64_t>(replay_layers_.size());
            replay_recall_ = Tensor({n, c.lin_v_heads, c.lin_v_dim});
        }
    } else {
        redo_ = Tensor({max_draft + 1, c.vocab});
    }
    snapshot_into(state_, snap_);  // allocate the snapshot buffers once
    draft_vocab_ = std::min(kDefaultDraftVocab, c.vocab);
    p_lookup_.fill(0.5);
    p_mtp_.fill(0.5);
    if (uses_mtp()) {
        BIBBITY_CHECK(w.mtp.has_value(), "SpeculativeDecoder: this checkpoint has no MTP block");
        mtp_kv_ = make_kv_cache(c, max_context);
        pend_ = Tensor({kPendingRows, c.hidden});
        mtp_out_ = Tensor({kPendingRows, c.hidden});
        chain_ = Tensor({2, c.hidden});
        mtp_head_ = Tensor({c.vocab + 1});
        verify_h_ = Tensor({max_draft + 1, c.hidden});
        mark_row_ = Tensor({1, c.hidden});
    }
}

// Each draft token examined is one accept/reject trial at its depth: the first `accepted`
// were accepted, and if `rejected`, the next one wasn't (later ones were never examined).
void SpeculativeDecoder::observe(DepthP& p, std::int64_t accepted, bool rejected) {
    for (std::int64_t i = 0; i < accepted; ++i) {
        auto& pi = p[static_cast<std::size_t>(i)];
        pi += kAlphaP * (1.0 - pi);
    }
    if (rejected) {
        auto& pi = p[static_cast<std::size_t>(accepted)];
        pi += kAlphaP * (0.0 - pi);
    }
}

SpeculativeDecoder::Choice SpeculativeDecoder::choose_k(std::int64_t cap, const DepthP& p,
                                                        double draft_ms) const {
    if (length_ == DraftLength::Fixed) return {cap, 0.0};
    const double d = step_ms_ > 0 ? step_ms_ : 1.0;
    const double s = (slope_ms_ > 0 ? slope_ms_ : 0.3 * d) + draft_ms;
    std::int64_t best_k = 0;
    double best = 1.0 / d;  // k = 0: one token per plain step
    double expected = 1.0;  // 1 + P_1 + ... + P_k
    double pk = 1.0;        // P_k
    for (std::int64_t k = 1; k <= cap; ++k) {
        pk *= p[static_cast<std::size_t>(k - 1)];
        expected += pk;
        const double cost =
            d + s * static_cast<double>(k) + snapshot_ms_ + rollback_ms_ * (1.0 - pk);
        if (expected / cost > best) {
            best = expected / cost;
            best_k = k;
        }
    }
    return {best_k, best};
}

void SpeculativeDecoder::reset() {
    reset_state(state_);
    context_.clear();
    mtp_kv_.len = 0;
    pend_n_ = 0;
    mark_pos_ = -1;
    shadow_ = -1;
}

void SpeculativeDecoder::prefill(std::span<const std::int32_t> prompt) {
    reset();
    absorb(prompt);
}

void SpeculativeDecoder::absorb(std::span<const std::int32_t> ids) {
    BIBBITY_CHECK(static_cast<std::int64_t>(context_.size()) >= state_.pos,
                  "SpeculativeDecoder: context shorter than the state");
    context_.resize(static_cast<std::size_t>(state_.pos));
    context_.insert(context_.end(), ids.begin(), ids.end());
    shadow_ = -1;
    if (!uses_mtp()) {
        bibbity::prefill(w_, c_, ids, state_, ws_, logits_.view());
        return;
    }
    // In chunk-sized pieces, so the hidden rows land straight in the pending buffer.
    for (std::size_t at = 0; at < ids.size();) {
        const auto n = static_cast<std::int64_t>(
            std::min<std::size_t>(ids.size() - at, static_cast<std::size_t>(ws_.max_chunk)));
        if (pend_n_ + n > kPendingRows) flush_pending();
        prefill_hidden(w_, c_, ids.subspan(at, static_cast<std::size_t>(n)), state_, ws_,
                       logits_.view(), pend_.view().slice(pend_n_, pend_n_ + n));
        pend_n_ += n;
        at += static_cast<std::size_t>(n);
    }
    flush_pending();  // the block's share of prefill belongs to prefill, not the first draft
}

void SpeculativeDecoder::save_mark() {
    snapshot_into(state_, mark_);
    mark_pos_ = state_.pos;
    if (!uses_mtp()) return;
    flush_pending();  // leaves the last position's row, whose next token isn't known yet
    mark_mtp_len_ = mtp_kv_.len;
    if (pend_n_ > 0) std::copy_n(pend_.data(), c_.hidden, mark_row_.data());
}

void SpeculativeDecoder::rewind_to_mark() {
    BIBBITY_CHECK(mark_pos_ >= 0, "SpeculativeDecoder: no mark to rewind to");
    restore_checkpoint(mark_, state_);  // DeltaNet state; sets state_.pos
    trim_kv(state_, mark_pos_);
    context_.resize(static_cast<std::size_t>(mark_pos_));
    shadow_ = -1;
    if (!uses_mtp()) return;
    mtp_kv_.len = mark_mtp_len_;
    pend_n_ = mark_pos_ - mark_mtp_len_;
    if (pend_n_ > 0) std::copy_n(mark_row_.data(), c_.hidden, pend_.data());
}

// mtp_forward, with short inputs sent through the small-batch GEMV a piece at a time.
void SpeculativeDecoder::mtp_rows(ConstTensorView hidden, std::span<const std::int32_t> next,
                                  TensorView out) {
    const std::int64_t n = hidden.shape(0);
    if (n > kSmallRowsMax) {
        mtp_forward(w_, c_, hidden, next, mtp_kv_, ws_, out);
        return;
    }
    const ops::SmallBatchScope small;
    for (std::int64_t at = 0; at < n; at += ops::kSmallBatchMax) {
        const std::int64_t to = std::min(n, at + ops::kSmallBatchMax);
        mtp_forward(w_, c_, hidden.slice(at, to),
                    next.subspan(static_cast<std::size_t>(at), static_cast<std::size_t>(to - at)),
                    mtp_kv_, ws_, out.slice(at, to));
    }
}

// Append hidden rows for the next positions; push older ones through the block if full.
void SpeculativeDecoder::push_pending(ConstTensorView rows) {
    const std::int64_t n = rows.shape(0);
    if (pend_n_ + n > kPendingRows) flush_pending();
    std::copy_n(rows.data(), n * c_.hidden, pend_.data() + pend_n_ * c_.hidden);
    pend_n_ += n;
}

// Run every pending row whose next token is known (all but the last) through the block.
void SpeculativeDecoder::flush_pending() {
    if (pend_n_ <= 1) return;
    const std::int64_t n = pend_n_ - 1;
    const std::int64_t first = mtp_kv_.len;  // position of pending row 0
    const std::span<const std::int32_t> next(context_.data() + first + 1,
                                             static_cast<std::size_t>(n));
    mtp_rows(pend_.view().slice(0, n), next, mtp_out_.view().slice(0, n));
    std::copy_n(pend_.data() + n * c_.hidden, c_.hidden, pend_.data());
    pend_n_ = 1;
}

// Up to k tokens after g, the token context_ ends with (the state has absorbed all before it).
// Returns the time spent guessing, after the catch-up: what drafting adds to a step. The
// catch-up is owed for every token whether or not it's drafted, so it's no cost of drafting.
double SpeculativeDecoder::draft_mtp(std::int64_t k, std::int32_t eos,
                                     std::vector<std::int32_t>& out) {
    out.clear();
    const std::int64_t n = pend_n_;
    BIBBITY_CHECK(n >= 1 && mtp_kv_.len + n == state_.pos,
                  "SpeculativeDecoder: MTP cache out of step with the state");
    const std::int64_t keep_len = state_.pos;  // the rows that pair real hidden states
    // Catch up: the pending rows, the last one paired with g. Its output is the first draft.
    mtp_rows(pend_.view().slice(0, n),
             std::span<const std::int32_t>(context_.data() + mtp_kv_.len + 1,
                                           static_cast<std::size_t>(n)),
             mtp_out_.view().slice(0, n));
    pend_n_ = 0;
    const auto t_guess = Clock::now();
    ConstTensorView y = mtp_out_.view().slice(n - 1, n);
    for (std::int64_t i = 0; i < k; ++i) {
        const std::int32_t extra = eos >= draft_vocab_ ? eos : -1;
        const std::int32_t d =
            mtp_draft_token(w_, y.row(0), draft_vocab_, extra, mtp_head_.view());
        out.push_back(d);
        if (i + 1 == k || d == eos) break;  // nothing follows the end of the reply
        // Chain: the block's own output stands in for the main model's hidden state.
        const TensorView next = chain_.view().slice(i % 2, i % 2 + 1);
        const std::int32_t one[] = {d};
        mtp_forward(w_, c_, y, one, mtp_kv_, ws_, next);
        y = next;
    }
    mtp_kv_.len = keep_len;  // drop the chained rows
    return ms_since(t_guess);
}

std::vector<std::int32_t> SpeculativeDecoder::generate_sampled(
    std::int64_t max_new, std::int32_t eos, Sampler& sampler,
    const std::function<void(std::int32_t)>& on_token) {
    const auto t_start = Clock::now();
    BIBBITY_CHECK(static_cast<std::int64_t>(context_.size()) >= state_.pos,
                  "SpeculativeDecoder: context shorter than the state");
    context_.resize(static_cast<std::size_t>(state_.pos));
    std::vector<std::int32_t> out;
    while (static_cast<std::int64_t>(out.size()) < max_new) {
        const std::int32_t g = sampler.sample(logits_.view());
        sampler.observe(g);
        out.push_back(g);
        context_.push_back(g);
        if (on_token) on_token(g);
        if (g == eos || static_cast<std::int64_t>(out.size()) == max_new) break;
        const std::int32_t one[] = {g};
        if (uses_mtp()) {
            if (pend_n_ + 1 > kPendingRows) flush_pending();
            forward_hidden(w_, c_, one, state_, ws_, logits_.view(),
                           pend_.view().slice(pend_n_, pend_n_ + 1));
            ++pend_n_;
        } else {
            forward(w_, c_, one, state_, ws_, logits_.view());
        }
        ++stats_.plain_steps;
    }
    stats_.total_ms += ms_since(t_start);
    return out;
}

std::vector<std::int32_t> SpeculativeDecoder::generate(
    std::int64_t max_new, std::int32_t eos, const std::function<void(std::int32_t)>& on_token) {
    const auto t_start = Clock::now();
    BIBBITY_CHECK(static_cast<std::int64_t>(context_.size()) >= state_.pos,
                  "SpeculativeDecoder: context shorter than the state");
    context_.resize(static_cast<std::size_t>(state_.pos));  // drop an unabsorbed last token
    std::vector<std::int32_t> out;
    while (static_cast<std::int64_t>(out.size()) < max_new) {
        const std::int32_t g = argmax(logits_.view());
        if (shadow_ >= 0) {  // prompt lookup's free guess from the last plain step
            ++stats_.shadows;
            stats_.shadow_hits += shadow_ == g ? 1 : 0;
            observe(p_lookup_, shadow_ == g ? 1 : 0, shadow_ != g);
            shadow_ = -1;
        }
        out.push_back(g);
        context_.push_back(g);
        if (on_token) on_token(g);
        if (g == eos || static_cast<std::int64_t>(out.size()) == max_new) break;

        // Pick a draft. Prompt lookup's first guess, if it has one, is kept as a shadow either
        // way. With both drafters, adaptive length takes whichever the cost model rates higher;
        // fixed length takes lookup when it finds a match.
        const std::int64_t budget = max_new - static_cast<std::int64_t>(out.size());
        const std::int64_t cap = std::min(max_draft_, budget);
        draft_.clear();
        bool from_mtp = false;
        std::int32_t lookup_guess = -1;
        Choice lookup;
        if (drafter_ != Drafter::Mtp) {
            lookup = choose_k(cap, p_lookup_, 0.0);
            draft_prompt_lookup(context_, std::max<std::int64_t>(lookup.k, 1), draft_);
            if (!draft_.empty()) lookup_guess = draft_[0];
            if (lookup.k == 0) draft_.clear();
        }
        if (uses_mtp()) {
            Choice mtp = choose_k(cap, p_mtp_, mtp_ms_);
            const bool lookup_wins =
                !draft_.empty() && (length_ == DraftLength::Fixed || lookup.rate >= mtp.rate);
            if (!lookup_wins) {
                draft_.clear();
                if (mtp.k == 0 && ++since_probe_ >= kProbeEvery) mtp.k = 1;
            }
            if (!lookup_wins && mtp.k > 0) {
                since_probe_ = 0;
                const auto t0 = Clock::now();
                const double guess_ms = draft_mtp(mtp.k, eos, draft_);
                stats_.draft_ms += ms_since(t0);
                ema(mtp_ms_, guess_ms / static_cast<double>(mtp.k), kAlphaCost);
                from_mtp = true;
            }
        }
        if (draft_.empty()) {
            if (length_ == DraftLength::Adaptive) shadow_ = lookup_guess;
            const auto t_step = Clock::now();
            const std::int32_t one[] = {g};
            if (uses_mtp()) {
                if (pend_n_ + 1 > kPendingRows) flush_pending();
                forward_hidden(w_, c_, one, state_, ws_, logits_.view(),
                               pend_.view().slice(pend_n_, pend_n_ + 1));
                ++pend_n_;
            } else {
                forward(w_, c_, one, state_, ws_, logits_.view());
            }
            ema(step_ms_, ms_since(t_step), kAlphaCost);
            ++stats_.plain_steps;
            continue;
        }

        chunk_.assign(1, g);
        chunk_.insert(chunk_.end(), draft_.begin(), draft_.end());
        const auto n = static_cast<std::int64_t>(chunk_.size());
        auto t0 = Clock::now();
        snapshot_into(state_, snap_);
        for (const DeltaNetState& d : state_.delta) {
            if (!d.s.empty()) {
                snap_logged_ = d.logged;
                break;
            }
        }
        const double snap_ms = ms_since(t0);
        stats_.snapshot_ms += snap_ms;
        ema(snapshot_ms_, snap_ms, kAlphaCost);

        t0 = Clock::now();
        const TensorView p = verify_.view().slice(0, n);
        forward_verify(w_, c_, chunk_, state_, ws_, p,
                       uses_mtp() ? verify_h_.view().slice(0, n) : TensorView());
        const double verify_ms = ms_since(t0);
        stats_.verify_ms += verify_ms;
        if (step_ms_ > 0) {
            ema(slope_ms_, std::max(0.0, (verify_ms - step_ms_) / static_cast<double>(n - 1)),
                kAlphaCost);
        }

        std::int64_t a = 0;
        while (a < n - 1 && draft_[static_cast<std::size_t>(a)] == argmax(p.row(a))) ++a;
        ++stats_.verifies;
        stats_.drafted += n - 1;
        stats_.accepted += a;
        if (from_mtp) {
            stats_.mtp_drafted += n - 1;
            stats_.mtp_accepted += a;
            observe(p_mtp_, a, a < n - 1);
            // The token after g is now known: score lookup's guess against it for free.
            if (lookup_guess >= 0 && length_ == DraftLength::Adaptive) {
                const bool hit = lookup_guess == argmax(p.row(0));
                ++stats_.shadows;
                stats_.shadow_hits += hit ? 1 : 0;
                observe(p_lookup_, hit ? 1 : 0, !hit);
            }
        } else {
            observe(p_lookup_, a, a < n - 1);
        }
        // As in plain decode, emit the token that ends generation without absorbing it.
        std::int64_t committed = 0;
        while (committed < a && committed + 1 < budget &&
               draft_[static_cast<std::size_t>(committed)] != eos) {
            ++committed;
        }
        const bool stop = committed < a;
        const std::int64_t emitted = stop ? committed + 1 : committed;
        for (std::int64_t i = 0; i < emitted; ++i) {
            const std::int32_t d = draft_[static_cast<std::size_t>(i)];
            out.push_back(d);
            context_.push_back(d);
            if (on_token) on_token(d);
        }
        std::copy_n(p.row(committed).data(), c_.vocab, logits_.data());
        const std::int64_t keep = committed + 1;  // includes g, absorbed in this verify pass
        if (keep < n) {
            t0 = Clock::now();
            roll_back(chunk_, keep);
            const double rb_ms = ms_since(t0);
            stats_.rollback_ms += rb_ms;
            ema(rollback_ms_, rb_ms, kAlphaCost);
            ++stats_.rollbacks;
        }
        if (uses_mtp()) push_pending(verify_h_.view().slice(0, keep));
        if (stop) break;
    }
    stats_.total_ms += ms_since(t_start);
    return out;
}

// The state has absorbed all of `chunk`; bring it back to having absorbed only its first
// `keep` tokens.
void SpeculativeDecoder::roll_back(std::span<const std::int32_t> chunk, std::int64_t keep) {
    const std::int64_t pos = snap_.pos + keep;
    if (rollback_ == Rollback::Recompute) {
        restore_checkpoint(snap_, state_);
        trim_kv(state_, snap_.pos);
        forward_verify(w_, c_, chunk.first(static_cast<std::size_t>(keep)), state_, ws_,
                       redo_.view().slice(0, keep));
        return;
    }
    const std::int64_t H = c_.lin_v_heads;
    const std::int64_t Dk = c_.lin_k_dim;
    const std::int64_t Dv = c_.lin_v_dim;
    const std::int64_t W = Dk + Dv + 2;
    // Restore one head and replay its kept tokens while the restored state is hot.
    auto replay_head = [&](int task) {
        const std::size_t l = replay_layers_[static_cast<std::size_t>(task / H)];
        const std::int64_t h = task % H;
        DeltaNetState& d = state_.delta[l];
        const DeltaNetState& base = snap_.delta[l];
        const std::int64_t offset = h * Dk * Dv;
        float* S = d.s.data() + offset;
        float* rc = replay_recall_.data() + task * Dv;
        std::copy_n(base.s.data() + offset, Dk * Dv, S);
        const std::int64_t R = d.log.shape(0);
        for (std::int64_t t = snap_logged_; t < snap_logged_ + keep; ++t) {
            const float* e = d.log.data() + ((t % R) * H + h) * W;
            layers::delta_rule_step(S, e, e + Dk, e[Dk + Dv], e[Dk + Dv + 1],
                                    nullptr, nullptr, rc, Dk, Dv);
        }
    };
    sched::pool().run(static_cast<int>(replay_layers_.size() * H), replay_head);
    for (std::size_t l : replay_layers_) {
        DeltaNetState& d = state_.delta[l];
        const DeltaNetState& base = snap_.delta[l];
        const std::int64_t R = d.conv_log.shape(0);
        // Conv state: the last K-1 rows of [snapshot's K-1 rows ; the kept tokens' inputs].
        const std::int64_t rows = d.conv.shape(0);
        const std::int64_t C = d.conv.shape(1);
        for (std::int64_t r = 0; r < rows; ++r) {
            const std::int64_t q = keep + r;  // index into the joined sequence
            const float* src = q < rows ? base.conv.data() + q * C
                                        : d.conv_log.data() + ((snap_logged_ + q - rows) % R) * C;
            std::memcpy(d.conv.data() + r * C, src, static_cast<std::size_t>(C) * sizeof(float));
        }
        d.logged = snap_logged_ + keep;
    }
    trim_kv(state_, pos);
    state_.pos = pos;
}

}  // namespace bibbity
