#include "model/speculative.h"

#include <algorithm>
#include <chrono>
#include <cstring>

#include "layers/delta_rule.h"
#include "ops/ops.h"
#include "runtime/check.h"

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

SpeculativeDecoder::SpeculativeDecoder(const ModelWeights& w, const ModelConfig& c,
                                       std::int64_t max_context, std::int64_t max_draft,
                                       Rollback rollback)
    : w_(w),
      c_(c),
      max_draft_(max_draft),
      rollback_(rollback),
      state_(make_state(c, max_context)),
      ws_(make_workspace(c, kDefaultChunk, max_context)),
      logits_({c.vocab}),
      verify_({max_draft + 1, c.vocab}),
      redo_({max_draft + 1, c.vocab}),
      rc_(static_cast<std::size_t>(c.lin_v_dim)) {
    BIBBITY_CHECK(max_draft >= 1 && max_draft + 1 <= ops::kSmallBatchMax,
                  "SpeculativeDecoder: max_draft must be 1 to kSmallBatchMax - 1");
    if (rollback_ == Rollback::Replay) enable_recurrence_log(state_, max_draft + 1);
    snapshot_into(state_, snap_);  // allocate the snapshot buffers once
}

void SpeculativeDecoder::prefill(std::span<const std::int32_t> prompt) {
    context_.assign(prompt.begin(), prompt.end());
    forward(w_, c_, prompt, state_, ws_, logits_.view());
}

std::vector<std::int32_t> SpeculativeDecoder::generate(std::int64_t max_new, std::int32_t eos) {
    const auto t_start = Clock::now();
    std::vector<std::int32_t> out;
    while (static_cast<std::int64_t>(out.size()) < max_new) {
        const std::int32_t g = argmax(logits_.view());
        out.push_back(g);
        context_.push_back(g);
        if (g == eos || static_cast<std::int64_t>(out.size()) == max_new) break;

        const std::int64_t budget = max_new - static_cast<std::int64_t>(out.size());
        draft_prompt_lookup(context_, std::min(max_draft_, budget), draft_);
        if (draft_.empty()) {
            const std::int32_t one[] = {g};
            forward(w_, c_, one, state_, ws_, logits_.view());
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
        stats_.snapshot_ms += ms_since(t0);

        t0 = Clock::now();
        const TensorView p = verify_.view().slice(0, n);
        forward_verify(w_, c_, chunk_, state_, ws_, p);
        stats_.verify_ms += ms_since(t0);

        std::int64_t a = 0;
        while (a < n - 1 && draft_[static_cast<std::size_t>(a)] == argmax(p.row(a))) ++a;
        ++stats_.verifies;
        stats_.drafted += n - 1;
        stats_.accepted += a;
        bool stop = false;
        for (std::int64_t i = 0; i < a && !stop; ++i) {
            const std::int32_t d = draft_[static_cast<std::size_t>(i)];
            out.push_back(d);
            context_.push_back(d);
            stop = d == eos;
        }
        std::copy_n(p.row(a).data(), c_.vocab, logits_.data());
        if (stop) break;
        if (a < n - 1) {
            t0 = Clock::now();
            roll_back(chunk_, a + 1);
            stats_.rollback_ms += ms_since(t0);
            ++stats_.rollbacks;
        }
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
        for (KVCache& kv : state_.kv) {
            if (!kv.k.empty()) kv.len = snap_.pos;
        }
        forward_verify(w_, c_, chunk.first(static_cast<std::size_t>(keep)), state_, ws_,
                       redo_.view().slice(0, keep));
        return;
    }
    for (std::size_t l = 0; l < state_.delta.size(); ++l) {
        DeltaNetState& d = state_.delta[l];
        if (d.s.empty()) continue;
        const DeltaNetState& base = snap_.delta[l];
        std::copy_n(base.s.data(), base.s.numel(), d.s.data());
        const std::int64_t H = d.s.shape(0);
        const std::int64_t Dk = d.s.shape(1);
        const std::int64_t Dv = d.s.shape(2);
        const std::int64_t W = Dk + Dv + 2;
        const std::int64_t R = d.log.shape(0);
        for (std::int64_t t = snap_logged_; t < snap_logged_ + keep; ++t) {
            for (std::int64_t h = 0; h < H; ++h) {
                const float* e = d.log.data() + ((t % R) * H + h) * W;
                layers::delta_rule_update(d.s.data() + h * Dk * Dv, e, e + Dk, e[Dk + Dv],
                                          e[Dk + Dv + 1], rc_.data(), Dk, Dv);
            }
        }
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
    for (KVCache& kv : state_.kv) {
        if (!kv.k.empty()) kv.len = pos;
    }
    state_.pos = pos;
}

}  // namespace bibbity
