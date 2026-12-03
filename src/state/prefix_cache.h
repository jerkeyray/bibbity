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
// v1 copies KV into the tree (the engine's KVCache still owns its own blocks) and never
// evicts: it's for measuring checkpoint policies, not for serving. Shared refcounted blocks
// and eviction come later.

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "loader/config.h"
#include "runtime/tensor.h"
#include "state/checkpoint.h"
#include "state/state.h"

namespace bibbity {

class PrefixCache {
  public:
    explicit PrefixCache(const ModelConfig& c);

    struct Hit {
        std::int64_t matched = 0;  // longest common prefix with something cached
        std::int64_t resume = 0;   // checkpoint position to resume at (0 = nothing reusable)
    };

    // Best resume point for a request: the largest checkpoint position on the matched path
    // that is <= matched and < tokens.size() (at least one token must run, for the logits).
    Hit lookup(std::span<const std::int32_t> tokens) const;

    // Put KV [0, hit.resume) and the checkpoint at hit.resume into `s`, a fresh state with
    // room for the request. Afterwards s.pos == hit.resume. No-op if hit.resume == 0.
    void restore(std::span<const std::int32_t> tokens, const Hit& hit, ModelState& s) const;

    // Add a processed request: `s` holds its KV for every position (s.pos == tokens.size()),
    // and `ckpts` the checkpoints taken while prefilling it. Tokens already in the tree are
    // shared; checkpoints already present at the same position are dropped.
    void insert(std::span<const std::int32_t> tokens, const ModelState& s,
                std::vector<StateCheckpoint> ckpts);

    std::int64_t tokens() const;       // positions stored (shared prefixes once)
    std::int64_t checkpoints() const;  // checkpoints stored
    std::int64_t kv_bytes() const;
    std::int64_t checkpoint_bytes() const;
    std::int64_t bytes() const { return kv_bytes() + checkpoint_bytes(); }

  private:
    struct Node {
        std::vector<std::int32_t> toks;
        std::int64_t start = 0;
        std::vector<Tensor> k, v;  // per attention layer (in attn_ order): [len, kv_heads, D]
        std::vector<StateCheckpoint> ckpts;  // ascending pos, each in (start, start + len]
        std::vector<std::unique_ptr<Node>> kids;

        std::int64_t len() const { return static_cast<std::int64_t>(toks.size()); }
        std::int64_t end() const { return start + len(); }
    };

    Node* kid_starting_with(const Node& n, std::int32_t tok) const;
    void split(Node& n, std::int64_t at);  // n keeps [start, start+at), a new kid the rest
    std::unique_ptr<Node> make_node(std::span<const std::int32_t> toks, std::int64_t start,
                                    const ModelState& s) const;
    template <class F>
    void for_each(const Node& n, F&& f) const;

    std::vector<std::int64_t> attn_;  // indices of the attention layers
    std::int64_t kv_heads_ = 0;
    std::int64_t head_dim_ = 0;
    Node root_;
};

}  // namespace bibbity
