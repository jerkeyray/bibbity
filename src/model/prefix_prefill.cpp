#include "model/prefix_prefill.h"

#include <algorithm>
#include <utility>
#include <vector>

#include "runtime/check.h"
#include "state/checkpoint.h"

namespace bibbity {

std::vector<PrefillPiece> plan_prefill(std::int64_t n, const PrefixCache::Hit& hit,
                                       const CheckpointPolicy& policy, bool caching) {
    // A branch checkpoint goes where this request stops matching the cache, if that's past
    // the resume point and before the end.
    const std::int64_t branch =
        policy.at_branch && hit.matched > hit.resume && hit.matched < n ? hit.matched : 0;
    std::vector<PrefillPiece> pieces;
    std::int64_t pos = hit.resume;
    while (pos < n) {
        std::int64_t end = n;
        if (policy.every > 0) end = std::min(n, (pos / policy.every + 1) * policy.every);
        if (branch > pos) end = std::min(end, branch);
        pos = end;
        const bool on_grid = policy.every > 0 && pos % policy.every == 0;
        const bool save = caching && (on_grid || pos == branch || (pos == n && policy.at_end));
        pieces.push_back({end, save});
    }
    return pieces;
}

PrefillStats prefill_with_cache(const ModelWeights& w, const ModelConfig& c, PrefixCache* cache,
                                const CheckpointPolicy& policy,
                                std::span<const std::int32_t> tokens, ModelState& state,
                                Workspace& ws, TensorView logits) {
    const auto n = static_cast<std::int64_t>(tokens.size());
    BIBBITY_CHECK(n > 0, "prefill_with_cache: empty prompt");
    BIBBITY_CHECK(state.pos == 0, "prefill_with_cache: needs a fresh state");
    PrefillStats st;
    st.tokens = n;

    PrefixCache::Hit hit;
    if (cache != nullptr) {
        hit = cache->lookup(tokens);
        cache->restore(tokens, hit, state);
    }
    st.matched = hit.matched;
    st.resumed = hit.resume;

    std::vector<StateCheckpoint> ckpts;
    std::int64_t pos = hit.resume;
    for (const PrefillPiece& piece : plan_prefill(n, hit, policy, cache != nullptr)) {
        const auto ids = tokens.subspan(static_cast<std::size_t>(pos),
                                        static_cast<std::size_t>(piece.end - pos));
        forward(w, c, ids, state, ws, logits);
        pos = piece.end;
        if (piece.save) ckpts.push_back(save_checkpoint(state));
    }
    st.computed = n - st.resumed;
    st.saved = static_cast<std::int64_t>(ckpts.size());
    if (cache != nullptr) cache->insert(tokens, &state, std::move(ckpts));
    return st;
}

PrefillStats simulate_prefill(PrefixCache& cache, const CheckpointPolicy& policy,
                              std::span<const std::int32_t> tokens) {
    const auto n = static_cast<std::int64_t>(tokens.size());
    BIBBITY_CHECK(n > 0, "simulate_prefill: empty prompt");
    PrefillStats st;
    st.tokens = n;
    const PrefixCache::Hit hit = cache.lookup(tokens);
    cache.mark_used(tokens, hit);
    st.matched = hit.matched;
    st.resumed = hit.resume;
    std::vector<StateCheckpoint> ckpts;
    for (const PrefillPiece& piece : plan_prefill(n, hit, policy, true)) {
        if (!piece.save) continue;
        StateCheckpoint c;
        c.pos = piece.end;
        ckpts.push_back(std::move(c));
    }
    st.computed = n - st.resumed;
    st.saved = static_cast<std::int64_t>(ckpts.size());
    cache.insert(tokens, nullptr, std::move(ckpts));
    return st;
}

}  // namespace bibbity
