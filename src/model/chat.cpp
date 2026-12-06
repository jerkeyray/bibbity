#include "model/chat.h"

#include <algorithm>
#include <chrono>

#include "model/forward.h"
#include "runtime/check.h"

namespace bibbity {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void trim_kv(ModelState& s, std::int64_t pos) {
    for (KVCache& kv : s.kv) {
        if (!kv.k.empty()) kv.len = pos;
    }
}

}  // namespace

ChatSession::ChatSession(const ModelWeights& w, const ModelConfig& c, std::int64_t max_context,
                         std::optional<SamplingParams> sampling)
    : w_(w),
      c_(c),
      max_context_(max_context),
      spec_(w, c, max_context, 7, Rollback::Replay, DraftLength::Adaptive) {
    if (sampling) sampler_.emplace(c.vocab, *sampling);
}

void ChatSession::reset() {
    reset_state(spec_.mutable_state());
    spec_.set_context({});
    snap_pos_ = 0;
}

TurnStats ChatSession::turn(std::span<const std::int32_t> conversation, std::int64_t header_end,
                            std::int64_t max_new, std::int32_t eos,
                            const std::function<void(std::int32_t)>& on_token) {
    const auto n = static_cast<std::int64_t>(conversation.size());
    BIBBITY_CHECK(n > 0 && n + max_new <= max_context_, "ChatSession: conversation too long");
    ModelState& st = spec_.mutable_state();
    TurnStats ts;
    const auto t0 = Clock::now();

    // How much of the new conversation the state has already absorbed.
    const std::vector<std::int32_t>& done = spec_.context();
    const std::int64_t absorbed =
        std::min<std::int64_t>(st.pos, static_cast<std::int64_t>(done.size()));
    std::int64_t match = 0;
    while (match < absorbed && match < n &&
           done[static_cast<std::size_t>(match)] == conversation[static_cast<std::size_t>(match)]) {
        ++match;
    }
    std::int64_t start = 0;
    if (match == st.pos && match < n) {
        start = match;  // a pure extension: keep going
    } else if (snap_pos_ > 0 && snap_pos_ <= match && snap_pos_ < n) {
        restore_checkpoint(snap_, st);  // DeltaNet state at snap_pos_; sets st.pos
        trim_kv(st, snap_pos_);         // KV for [0, snap_pos_) is still in place
        start = snap_pos_;
    } else {
        reset_state(st);
        snap_pos_ = 0;
    }

    // Prefill [start, n), stopping at this turn's header to snapshot the state there.
    auto prefill = [&](std::int64_t from, std::int64_t to) {
        const auto ids = conversation.subspan(static_cast<std::size_t>(from),
                                              static_cast<std::size_t>(to - from));
        forward(w_, c_, ids, st, spec_.workspace(), spec_.logits());
    };
    if (header_end > start && header_end < n) {
        prefill(start, header_end);
        snapshot_into(st, snap_);
        snap_pos_ = header_end;
        prefill(header_end, n);
    } else {
        prefill(start, n);
    }
    spec_.set_context(conversation);
    ts.reused = start;
    ts.prefilled = n - start;
    ts.prefill_ms = ms_since(t0);

    const SpecStats before = spec_.stats();
    const auto t1 = Clock::now();
    const std::vector<std::int32_t> out =
        sampler_ ? spec_.generate_sampled(max_new, eos, *sampler_, on_token)
                 : spec_.generate(max_new, eos, on_token);
    ts.decode_ms = ms_since(t1);
    ts.tokens = static_cast<std::int64_t>(out.size());
    ts.ended = !out.empty() && out.back() == eos;
    ts.drafted = spec_.stats().drafted - before.drafted;
    ts.accepted = spec_.stats().accepted - before.accepted;
    return ts;
}

}  // namespace bibbity
