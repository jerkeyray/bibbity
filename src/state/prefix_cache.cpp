#include "state/prefix_cache.h"

#include <algorithm>
#include <utility>

#include "runtime/check.h"

namespace bibbity {

PrefixCache::PrefixCache(const ModelConfig& c) : kv_heads_(c.n_kv_heads), head_dim_(c.head_dim) {
    for (std::int64_t l = 0; l < c.n_layers(); ++l) {
        if (c.layers[static_cast<std::size_t>(l)] == LayerType::Attention) attn_.push_back(l);
    }
}

PrefixCache::Node* PrefixCache::kid_starting_with(const Node& n, std::int32_t tok) const {
    for (const auto& k : n.kids) {
        if (k->toks.front() == tok) return k.get();
    }
    return nullptr;
}

// A node for tokens [start, start + toks.size()), with KV copied from `s` (which must have
// those positions filled).
std::unique_ptr<PrefixCache::Node> PrefixCache::make_node(std::span<const std::int32_t> toks,
                                                          std::int64_t start,
                                                          const ModelState& s) const {
    auto n = std::make_unique<Node>();
    n->toks.assign(toks.begin(), toks.end());
    n->start = start;
    const std::int64_t len = n->len();
    for (const std::int64_t l : attn_) {
        const KVCache& kv = s.kv[static_cast<std::size_t>(l)];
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
                                   [&](const StateCheckpoint& c) { return c.pos > cut; });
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
        for (const StateCheckpoint& c : kid->ckpts) {
            if (c.pos <= pos + i && c.pos < n) hit.resume = std::max(hit.resume, c.pos);
        }
        pos += i;
        if (i < kid->len()) break;
        node = kid;
    }
    hit.matched = pos;
    return hit;
}

void PrefixCache::restore(std::span<const std::int32_t> tokens, const Hit& hit,
                          ModelState& s) const {
    if (hit.resume == 0) return;
    BIBBITY_CHECK(s.pos == 0, "PrefixCache::restore: needs a fresh state");
    const StateCheckpoint* ckpt = nullptr;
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
        for (const StateCheckpoint& c : kid->ckpts) {
            if (c.pos == hit.resume) ckpt = &c;
        }
        pos += take;
        node = kid;
    }
    BIBBITY_CHECK(ckpt != nullptr, "PrefixCache::restore: no checkpoint at the resume point");
    restore_checkpoint(*ckpt, s);
    for (const std::int64_t l : attn_) s.kv[static_cast<std::size_t>(l)].len = hit.resume;
}

void PrefixCache::insert(std::span<const std::int32_t> tokens, const ModelState& s,
                         std::vector<StateCheckpoint> ckpts) {
    const auto n = static_cast<std::int64_t>(tokens.size());
    BIBBITY_CHECK(s.pos == n, "PrefixCache::insert: state must have processed every token");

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
                    [](const StateCheckpoint& a, std::int64_t q) { return a.pos < q; });
                if (it == kid->ckpts.end() || it->pos != c.pos) kid->ckpts.insert(it, std::move(c));
                break;
            }
            p = kid->end();
            at = kid;
        }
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

std::int64_t PrefixCache::checkpoint_bytes() const {
    std::int64_t b = 0;
    for_each(root_, [&](const Node& n) {
        for (const StateCheckpoint& c : n.ckpts) b += c.bytes();
    });
    return b;
}

}  // namespace bibbity
