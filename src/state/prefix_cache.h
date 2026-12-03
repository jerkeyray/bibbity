#pragma once
// A prefix cache for a hybrid model (R1, docs/design/r1-prefix-cache.md).
//
// A radix tree over token ids. Each node is one edge's span of tokens [start, start + len)
// and holds:
//   - the attention layers' K and V for those positions (valid for any resume point), and
//   - DeltaNet checkpoints saved at positions inside the span (pos in (start, start+len]):
//     the only places a sequence can resume, because DeltaNet state exists only where saved.
// Shared prefixes are stored once, so the byte counts are what a real cache would hold.
//
// Eviction (R1 experiment 2): set_budget() caps the bytes of checkpoints. After each insert
// the cache evicts checkpoints, one at a time, by the chosen rule until it fits. KV isn't
// evicted: it's ~25x smaller per position than checkpoints are per position kept, and it
// isn't the hybrid-specific question.
//
// Storage::MetadataOnly keeps the tree, positions and use counts but no KV or state. Token
// counts depend only on which checkpoints exist, so a metadata-only cache driven by
// simulate_prefill() (model/prefix_prefill.h) gives exactly the counts a real run would, in
// microseconds instead of minutes (checked by E2E.PrefixCacheSimulationMatchesReal).
//
// v1 copies KV into the tree (the engine's KVCache still owns its own blocks). Shared
// refcounted blocks come later.

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "loader/config.h"
#include "runtime/tensor.h"
#include "state/checkpoint.h"
#include "state/state.h"

namespace bibbity {

enum class Eviction {
    None,     // no budget
    LRU,      // least recently used (created or resumed from)
    LFU,      // fewest resumes, then least recently used
    Utility,  // lowest (tokens it saves per resume) x (1 + resumes) / (1 + age)
};

const char* eviction_name(Eviction e);

class PrefixCache {
  public:
    enum class Storage { Data, MetadataOnly };

    explicit PrefixCache(const ModelConfig& c, Storage storage = Storage::Data);

    // Cap checkpoint bytes at `bytes`, evicting by `rule`. Eviction::None or bytes <= 0
    // removes the cap.
    void set_budget(std::int64_t bytes, Eviction rule);

    struct Hit {
        std::int64_t matched = 0;  // longest common prefix with something cached
        std::int64_t resume = 0;   // checkpoint position to resume at (0 = nothing reusable)
    };

    // Best resume point for a request: the largest checkpoint position on the matched path
    // that is <= matched and < tokens.size() (at least one token must run, for the logits).
    Hit lookup(std::span<const std::int32_t> tokens) const;

    // Put KV [0, hit.resume) and the checkpoint at hit.resume into `s`, a fresh state with
    // room for the request, and count the checkpoint as used. Afterwards s.pos ==
    // hit.resume. No-op if hit.resume == 0. Storage::Data only.
    void restore(std::span<const std::int32_t> tokens, const Hit& hit, ModelState& s);

    // Count the checkpoint at hit.resume as used, without restoring anything (simulation).
    void mark_used(std::span<const std::int32_t> tokens, const Hit& hit);

    // Add a processed request with the checkpoints taken while prefilling it, then evict
    // down to the budget. Storage::Data: `s` holds the request's KV for every position
    // (s->pos == tokens.size()). MetadataOnly: s is nullptr and only each ckpt's pos is used.
    // Tokens already in the tree are shared; checkpoints already present at the same
    // position are dropped. Each insert is one tick of the cache's clock.
    void insert(std::span<const std::int32_t> tokens, const ModelState* s,
                std::vector<StateCheckpoint> ckpts);

    std::int64_t tokens() const;       // positions stored (shared prefixes once)
    std::int64_t checkpoints() const;  // checkpoints stored
    std::int64_t kv_bytes() const;
    std::int64_t checkpoint_bytes() const { return checkpoints() * checkpoint_size_; }
    std::int64_t bytes() const { return kv_bytes() + checkpoint_bytes(); }
    std::int64_t checkpoint_size() const { return checkpoint_size_; }  // 20.2 MB for Qwen3.5
    std::int64_t evictions() const { return evictions_; }

  private:
    struct Entry {
        StateCheckpoint ckpt;  // MetadataOnly: only pos is set
        std::uint64_t last_used = 0;
        std::int64_t hits = 0;  // times a request resumed from it
    };

    struct Node {
        std::vector<std::int32_t> toks;
        std::int64_t start = 0;
        std::vector<Tensor> k, v;  // per attention layer (in attn_ order): [len, kv_heads, D]
        std::vector<Entry> ckpts;  // ascending pos, each in (start, start + len]
        std::vector<std::unique_ptr<Node>> kids;

        std::int64_t len() const { return static_cast<std::int64_t>(toks.size()); }
        std::int64_t end() const { return start + len(); }
    };

    Node* kid_starting_with(const Node& n, std::int32_t tok) const;
    void split(Node& n, std::int64_t at);  // n keeps [start, start+at), a new kid the rest
    std::unique_ptr<Node> make_node(std::span<const std::int32_t> toks, std::int64_t start,
                                    const ModelState* s) const;
    Entry* find_entry(std::span<const std::int32_t> tokens, std::int64_t pos);
    void evict_to_budget();
    template <class F>
    void for_each(const Node& n, F&& f) const;

    Storage storage_;
    std::vector<std::int64_t> attn_;  // indices of the attention layers
    std::int64_t kv_heads_ = 0;
    std::int64_t head_dim_ = 0;
    std::int64_t checkpoint_size_ = 0;
    std::int64_t budget_ = 0;
    Eviction rule_ = Eviction::None;
    std::uint64_t clock_ = 0;
    std::int64_t evictions_ = 0;
    Node root_;
};

}  // namespace bibbity
