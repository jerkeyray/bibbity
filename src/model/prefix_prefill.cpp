#include "model/prefix_prefill.h"

#include <algorithm>
#include <utility>
#include <vector>

#include "runtime/check.h"
#include "state/checkpoint.h"

namespace bibbity {

PrefillStats prefill_with_cache(const ModelWeights& w, const ModelConfig& c, PrefixCache* cache,
                                const CheckpointPolicy& policy,
                                std::span<const std::int32_t> tokens, ModelState& state,
                                Workspace& ws, TensorView logits) {
    const auto n = static_cast<std::int64_t>(tokens.size());
    BIBBITY_CHECK(n > 0, "prefill_with_cache: empty prompt");
    BIBBITY_CHECK(state.pos == 0, "prefill_with_cache: needs a fresh state");
    PrefillStats st;
    st.tokens = n;

    if (cache != nullptr) {
        const PrefixCache::Hit hit = cache->lookup(tokens);
        st.matched = hit.matched;
        st.resumed = hit.resume;
        cache->restore(tokens, hit, state);
    }

    // Prefill [resumed, n) in pieces ending at each checkpoint position.
    std::vector<StateCheckpoint> ckpts;
    std::int64_t pos = st.resumed;
    const std::int64_t branch =
        policy.at_branch && st.matched > st.resumed && st.matched < n ? st.matched : 0;
    while (pos < n) {
        std::int64_t end = n;
        if (policy.every > 0) end = std::min(n, (pos / policy.every + 1) * policy.every);
        if (branch > pos) end = std::min(end, branch);
        const auto piece = tokens.subspan(static_cast<std::size_t>(pos),
                                          static_cast<std::size_t>(end - pos));
        forward(w, c, piece, state, ws, logits);
        pos = end;
        const bool on_grid = policy.every > 0 && pos % policy.every == 0;
        if (cache != nullptr && (on_grid || pos == branch || (pos == n && policy.at_end))) {
            ckpts.push_back(save_checkpoint(state));
        }
    }
    st.computed = n - st.resumed;
    st.saved = static_cast<std::int64_t>(ckpts.size());
    if (cache != nullptr) cache->insert(tokens, state, std::move(ckpts));
    return st;
}

}  // namespace bibbity
