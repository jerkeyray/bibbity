#pragma once
// Prefill a request through a PrefixCache (R1): resume from the best checkpoint, prefill the
// rest, saving checkpoints where the policy says, then add the request to the cache.
//
// Splitting a prefill at checkpoint positions is exact (chunked prefill gives the same
// logits bit for bit), so a request served from the cache gets exactly the logits it would
// get from scratch (CR-7: E2E.PrefixCacheEqualsFromScratch in tests/golden/golden_test.cpp).

#include <cstdint>
#include <span>
#include <vector>

#include "loader/config.h"
#include "model/forward.h"
#include "model/weights.h"
#include "state/prefix_cache.h"
#include "state/state.h"

namespace bibbity {

// Where to save DeltaNet checkpoints while prefilling a request.
struct CheckpointPolicy {
    std::int64_t every = 0;  // at every multiple of this position (0 = never)
    bool at_end = false;     // after the request's last prompt token
    // At the branch point: where this request stops matching the cache (lookup's `matched`),
    // if that's past the resume point. The state there didn't exist when the first request
    // went by (nobody knew it would be a branch), but this request's prefill passes through
    // it, so it can save it for every later request that shares the same prefix.
    bool at_branch = false;
};

struct PrefillStats {
    std::int64_t tokens = 0;    // prompt length
    std::int64_t matched = 0;   // longest prefix found in the cache
    std::int64_t resumed = 0;   // position resumed at (tokens not recomputed)
    std::int64_t computed = 0;  // tokens actually prefilled = tokens - resumed
    std::int64_t saved = 0;     // checkpoints taken
};

// How a request's prefill is cut: pieces of [previous end, end), saving a checkpoint after
// the pieces marked `save`. Shared by the real run and the simulation so they can't drift.
struct PrefillPiece {
    std::int64_t end = 0;
    bool save = false;
};
std::vector<PrefillPiece> plan_prefill(std::int64_t n, const PrefixCache::Hit& hit,
                                       const CheckpointPolicy& policy, bool caching);

// `state` must be fresh (pos 0) with room for the prompt; `logits` gets the last token's.
// With cache == nullptr it's a plain prefill (the no-cache baseline).
PrefillStats prefill_with_cache(const ModelWeights& w, const ModelConfig& c, PrefixCache* cache,
                                const CheckpointPolicy& policy,
                                std::span<const std::int32_t> tokens, ModelState& state,
                                Workspace& ws, TensorView logits);

// The same decisions on a metadata-only cache (PrefixCache::Storage::MetadataOnly), without
// running the model: identical stats in microseconds. For sweeping eviction rules and
// budgets over many requests.
PrefillStats simulate_prefill(PrefixCache& cache, const CheckpointPolicy& policy,
                              std::span<const std::int32_t> tokens);

}  // namespace bibbity
