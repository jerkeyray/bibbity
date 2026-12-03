#include "state/prefix_cache.h"

#include <algorithm>
#include <utility>

#include "runtime/check.h"

namespace bibbity {

const char* eviction_name(Eviction e) {
    switch (e) {
        case Eviction::None:
            return "none";
        case Eviction::LRU:
            return "LRU";
        case Eviction::LFU:
            return "LFU";
        case Eviction::Utility:
            return "utility";
    }
    return "?";
}

PrefixCache::PrefixCache(const ModelConfig& c, Storage storage)
    : storage_(storage), kv_heads_(c.n_kv_heads), head_dim_(c.head_dim) {
    std::int64_t n_delta = 0;
    for (std::int64_t l = 0; l < c.n_layers(); ++l) {
        if (c.layers[static_cast<std::size_t>(l)] == LayerType::Attention) {
            attn_.push_back(l);
        } else {
            ++n_delta;
        }
    }
    // Same as StateCheckpoint::bytes(): recurrent state + conv state, fp32, per DeltaNet layer.
    checkpoint_size_ = n_delta *
                       (c.lin_v_heads * c.lin_k_dim * c.lin_v_dim +
                        (c.conv_kernel - 1) * c.lin_qkv_dim()) *
                       4;
}

void PrefixCache::set_budget(std::int64_t bytes, Eviction rule) {
    budget_ = rule == Eviction::None ? 0 : bytes;
    rule_ = rule;
    evict_to_budget();
}

PrefixCache::Node* PrefixCache::kid_starting_with(const Node& n, std::int32_t tok) const {
    for (const auto& k : n.kids) {
        if (k->toks.front() == tok) return k.get();
    }
    return nullptr;
}

// A node for tokens [start, start + toks.size()), with KV copied from `s` (which must have
// those positions filled) unless the cache is metadata-only.
std::unique_ptr<PrefixCache::Node> PrefixCache::make_node(std::span<const std::int32_t> toks,
                                                          std::int64_t start,
                                                          const ModelState* s) const {
    auto n = std::make_unique<Node>();
    n->toks.assign(toks.begin(), toks.end());
    n->start = start;
    if (storage_ == Storage::MetadataOnly) return n;
    const std::int64_t len = n->len();
    for (const std::int64_t l : attn_) {
        const KVCache& kv = s->kv[static_cast<std::size_t>(l)];
        BIBBITY_CHECK(kv.len >= start + len, "PrefixCache: state doesn't cover the tokens");
        Tensor k({len, kv_heads_, head_dim_});
        Tensor v({len, kv_heads_, head_dim_});
        for (std::int64_t p = 0; p < len; ++p) {
            for (std::int64_t h = 0; h < kv_heads_; ++h) {
                const std::int64_t o = (p * kv_heads_ + h) * head_dim_;
                std::copy_n(kv.key(start + p, h), head_dim_, k.data() + o);
                std::copy_n(kv.value(start + p, h), head_dim_, v.data() + o);
            }
        }
        n->k.push_back(std::move(k));
        n->v.push_back(std::move(v));
    }
    return n;
}

void PrefixCache::split(Node& n, std::int64_t at) {
    BIBBITY_CHECK(at > 0 && at < n.len(), "PrefixCache::split: must be inside the edge");
    auto tail = std::make_unique<Node>();
    tail->toks.assign(n.toks.begin() + at, n.toks.end());
    tail->start = n.start + at;
    const std::int64_t row = kv_heads_ * head_dim_;
    for (std::size_t i = 0; i < n.k.size(); ++i) {
        const std::int64_t len = n.len();
        Tensor hk({at, kv_heads_, head_dim_}), hv({at, kv_heads_, head_dim_});
        Tensor tk({len - at, kv_heads_, head_dim_}), tv({len - at, kv_heads_, head_dim_});
        std::copy_n(n.k[i].data(), at * row, hk.data());
        std::copy_n(n.v[i].data(), at * row, hv.data());
        std::copy_n(n.k[i].data() + at * row, (len - at) * row, tk.data());
        std::copy_n(n.v[i].data() + at * row, (len - at) * row, tv.data());
        n.k[i] = std::move(hk);
        n.v[i] = std::move(hv);
        tail->k.push_back(std::move(tk));
        tail->v.push_back(std::move(tv));
    }
    const std::int64_t cut = n.start + at;  // checkpoints at pos <= cut stay with the head
    auto first_tail = std::find_if(n.ckpts.begin(), n.ckpts.end(),
                                   [&](const Entry& e) { return e.ckpt.pos > cut; });
    for (auto it = first_tail; it != n.ckpts.end(); ++it) tail->ckpts.push_back(std::move(*it));
    n.ckpts.erase(first_tail, n.ckpts.end());
    tail->kids = std::move(n.kids);
    n.kids.clear();
    n.toks.resize(static_cast<std::size_t>(at));
    n.kids.push_back(std::move(tail));
}

PrefixCache::Hit PrefixCache::lookup(std::span<const std::int32_t> tokens) const {
    Hit hit;
    const auto n = static_cast<std::int64_t>(tokens.size());
    const Node* node = &root_;
    std::int64_t pos = 0;
    while (pos < n) {
        const Node* kid = kid_starting_with(*node, tokens[static_cast<std::size_t>(pos)]);
        if (kid == nullptr) break;
        std::int64_t i = 0;
        while (i < kid->len() && pos + i < n && kid->toks[static_cast<std::size_t>(i)] ==
                                                    tokens[static_cast<std::size_t>(pos + i)]) {
            ++i;
        }
        for (const Entry& e : kid->ckpts) {
            const std::int64_t p = e.ckpt.pos;
            if (p <= pos + i && p < n) hit.resume = std::max(hit.resume, p);
        }
        pos += i;
        if (i < kid->len()) break;
        node = kid;
    }
    hit.matched = pos;
    return hit;
}

// The entry at `pos` on the path of `tokens`, or nullptr.
PrefixCache::Entry* PrefixCache::find_entry(std::span<const std::int32_t> tokens,
                                            std::int64_t pos) {
    Node* node = &root_;
    std::int64_t p = 0;
    while (p < pos) {
        Node* kid = kid_starting_with(*node, tokens[static_cast<std::size_t>(p)]);
        if (kid == nullptr) return nullptr;
        if (pos <= kid->end()) {
            for (Entry& e : kid->ckpts) {
                if (e.ckpt.pos == pos) return &e;
            }
            return nullptr;
        }
        p = kid->end();
        node = kid;
    }
    return nullptr;
}

void PrefixCache::mark_used(std::span<const std::int32_t> tokens, const Hit& hit) {
    if (hit.resume == 0) return;
    Entry* e = find_entry(tokens, hit.resume);
    BIBBITY_CHECK(e != nullptr, "PrefixCache: no checkpoint at the resume point");
    e->hits += 1;
    e->last_used = clock_;
}

void PrefixCache::restore(std::span<const std::int32_t> tokens, const Hit& hit,
                          ModelState& s) {
    if (hit.resume == 0) return;
    BIBBITY_CHECK(storage_ == Storage::Data, "PrefixCache::restore: metadata-only cache");
    BIBBITY_CHECK(s.pos == 0, "PrefixCache::restore: needs a fresh state");
    const Node* node = &root_;
    std::int64_t pos = 0;
    while (pos < hit.resume) {
        const Node* kid = kid_starting_with(*node, tokens[static_cast<std::size_t>(pos)]);
        BIBBITY_CHECK(kid != nullptr, "PrefixCache::restore: hit doesn't match the tree");
        const std::int64_t take = std::min(kid->len(), hit.resume - pos);
        for (std::size_t i = 0; i < attn_.size(); ++i) {
            KVCache& kv = s.kv[static_cast<std::size_t>(attn_[i])];
            BIBBITY_CHECK(kv.capacity() >= hit.resume, "PrefixCache::restore: state too small");
            for (std::int64_t p = 0; p < take; ++p) {
                for (std::int64_t h = 0; h < kv_heads_; ++h) {
                    const std::int64_t o = (p * kv_heads_ + h) * head_dim_;
                    std::copy_n(kid->k[i].data() + o, head_dim_, kv.key(pos + p, h));
                    std::copy_n(kid->v[i].data() + o, head_dim_, kv.value(pos + p, h));
                }
            }
        }
        pos += take;
        node = kid;
    }
    Entry* e = find_entry(tokens, hit.resume);
    BIBBITY_CHECK(e != nullptr, "PrefixCache::restore: no checkpoint at the resume point");
    restore_checkpoint(e->ckpt, s);
    for (const std::int64_t l : attn_) s.kv[static_cast<std::size_t>(l)].len = hit.resume;
    e->hits += 1;
    e->last_used = clock_;
}

void PrefixCache::insert(std::span<const std::int32_t> tokens, const ModelState* s,
                         std::vector<StateCheckpoint> ckpts) {
    const auto n = static_cast<std::int64_t>(tokens.size());
    if (storage_ == Storage::Data) {
        BIBBITY_CHECK(s != nullptr && s->pos == n,
                      "PrefixCache::insert: state must have processed every token");
    }

    // 1. Make the path for `tokens` exist, sharing what's there.
    Node* node = &root_;
    std::int64_t pos = 0;
    while (pos < n) {
        Node* kid = kid_starting_with(*node, tokens[static_cast<std::size_t>(pos)]);
        if (kid == nullptr) {
            node->kids.push_back(make_node(tokens.subspan(static_cast<std::size_t>(pos)), pos, s));
            break;
        }
        std::int64_t i = 0;
        while (i < kid->len() && pos + i < n && kid->toks[static_cast<std::size_t>(i)] ==
                                                    tokens[static_cast<std::size_t>(pos + i)]) {
            ++i;
        }
        if (i < kid->len()) {
            split(*kid, i);  // the shared part stays in kid
            if (pos + i < n) {
                kid->kids.push_back(
                    make_node(tokens.subspan(static_cast<std::size_t>(pos + i)), pos + i, s));
            }
            break;
        }
        pos += i;
        node = kid;
    }

    // 2. Attach each checkpoint to the node covering its position, unless one is there.
    // Dropping a duplicate is safe only because the state after p tokens is a pure function
    // of those tokens, bit for bit (CR-7): any checkpoint at the same position on the same
    // path holds identical bytes. A nondeterministic kernel would break this silently.
    for (StateCheckpoint& c : ckpts) {
        if (c.pos <= 0 || c.pos > n) continue;
        Node* at = &root_;
        std::int64_t p = 0;
        while (true) {
            Node* kid = kid_starting_with(*at, tokens[static_cast<std::size_t>(p)]);
            BIBBITY_CHECK(kid != nullptr, "PrefixCache::insert: path missing");
            if (c.pos <= kid->end()) {
                auto it = std::lower_bound(
                    kid->ckpts.begin(), kid->ckpts.end(), c.pos,
                    [](const Entry& a, std::int64_t q) { return a.ckpt.pos < q; });
                if (it == kid->ckpts.end() || it->ckpt.pos != c.pos) {
                    kid->ckpts.insert(it, Entry{std::move(c), clock_, 0});
                }
                break;
            }
            p = kid->end();
            at = kid;
        }
    }
    evict_to_budget();
    ++clock_;
}

// Evict one checkpoint at a time until the checkpoints fit the budget. Each pass scans the
// whole tree (fine at experiment scale), carrying the position of the nearest checkpoint
// above each one on its path: the "gap" a checkpoint saves over falling back to that one.
void PrefixCache::evict_to_budget() {
    if (rule_ == Eviction::None || budget_ <= 0) return;
    while (checkpoint_bytes() > budget_ && checkpoints() > 0) {
        Node* victim_node = nullptr;
        std::size_t victim_idx = 0;
        double best_score = 0.0;
        std::uint64_t best_used = 0;
        std::int64_t best_hits = 0;
        auto consider = [&](Node& node, std::size_t i, std::int64_t prev_pos) {
            const Entry& e = node.ckpts[i];
            const auto gap = static_cast<double>(e.ckpt.pos - prev_pos);
            const auto age = static_cast<double>(clock_ - e.last_used);
            const double score = gap * (1.0 + static_cast<double>(e.hits)) / (1.0 + age);
            bool better = victim_node == nullptr;
            if (!better) {
                switch (rule_) {
                    case Eviction::LRU:
                        better = e.last_used < best_used ||
                                 (e.last_used == best_used && e.hits < best_hits);
                        break;
                    case Eviction::LFU:
                        better = e.hits < best_hits ||
                                 (e.hits == best_hits && e.last_used < best_used);
                        break;
                    case Eviction::Utility:
                        better = score < best_score;
                        break;
                    case Eviction::None:
                        break;
                }
            }
            if (better) {
                victim_node = &node;
                victim_idx = i;
                best_score = score;
                best_used = e.last_used;
                best_hits = e.hits;
            }
        };
        // Depth-first, in insertion order: ties go to the first checkpoint found.
        auto walk = [&](auto& self, Node& node, std::int64_t prev_pos) -> void {
            for (auto& kid : node.kids) {
                std::int64_t prev = prev_pos;
                for (std::size_t i = 0; i < kid->ckpts.size(); ++i) {
                    consider(*kid, i, prev);
                    prev = kid->ckpts[i].ckpt.pos;
                }
                self(self, *kid, prev);
            }
        };
        walk(walk, root_, 0);
        victim_node->ckpts.erase(victim_node->ckpts.begin() +
                                 static_cast<std::ptrdiff_t>(victim_idx));
        ++evictions_;
    }
}

template <class F>
void PrefixCache::for_each(const Node& n, F&& f) const {
    for (const auto& k : n.kids) {
        f(*k);
        for_each(*k, f);
    }
}

std::int64_t PrefixCache::tokens() const {
    std::int64_t t = 0;
    for_each(root_, [&](const Node& n) { t += n.len(); });
    return t;
}

std::int64_t PrefixCache::checkpoints() const {
    std::int64_t c = 0;
    for_each(root_, [&](const Node& n) { c += static_cast<std::int64_t>(n.ckpts.size()); });
    return c;
}

std::int64_t PrefixCache::kv_bytes() const {
    const auto per_token = static_cast<std::int64_t>(attn_.size()) * 2 * kv_heads_ * head_dim_ * 4;
    return tokens() * per_token;
}

}  // namespace bibbity
