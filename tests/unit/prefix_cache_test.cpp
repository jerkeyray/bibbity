// PrefixCache's tree logic, without the model: a tiny config and a fake "forward" whose state
// after p tokens is a hash of tokens [0, p). If restore puts back the right KV and the right
// checkpoint, the restored state equals the fake forward run from scratch.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include "loader/config.h"
#include "model/prefix_prefill.h"
#include "state/checkpoint.h"
#include "state/prefix_cache.h"
#include "state/state.h"

namespace bibbity {
namespace {

ModelConfig tiny_config() {
    ModelConfig c;
    c.layers = {LayerType::DeltaNet, LayerType::Attention, LayerType::DeltaNet};
    c.n_heads = 1;
    c.n_kv_heads = 1;
    c.head_dim = 2;
    c.lin_k_heads = 1;
    c.lin_v_heads = 1;
    c.lin_k_dim = 2;
    c.lin_v_dim = 2;
    c.conv_kernel = 2;
    return c;
}

// Process tokens [s.pos, to) of `toks`: every value becomes a running hash of the prefix.
void fake_forward(const std::vector<std::int32_t>& toks, std::int64_t to, ModelState& s) {
    for (; s.pos < to; ++s.pos) {
        const float prev = s.delta[0].s.data()[0];
        const auto tok = static_cast<float>(toks[static_cast<std::size_t>(s.pos)]);
        const float h = std::fmod(prev * 3.0f + tok + 1.0f, 997.0f);
        for (DeltaNetState& d : s.delta) {
            if (d.s.empty()) continue;
            for (std::int64_t i = 0; i < d.s.numel(); ++i) d.s.data()[i] = h;
            for (std::int64_t i = 0; i < d.conv.numel(); ++i) d.conv.data()[i] = h + 0.25f;
        }
        KVCache& kv = s.kv[1];
        kv.key(s.pos, 0)[0] = h;
        kv.key(s.pos, 0)[1] = h + 1.0f;
        kv.value(s.pos, 0)[0] = h + 0.5f;
        kv.value(s.pos, 0)[1] = h + 1.5f;
        kv.len = s.pos + 1;
    }
}

// Run a request "from scratch", taking checkpoints at `at`, and insert it.
void add(PrefixCache& cache, const ModelConfig& c, const std::vector<std::int32_t>& toks,
         std::vector<std::int64_t> at) {
    ModelState s = make_state(c, 64);
    std::vector<StateCheckpoint> ckpts;
    for (std::int64_t p : at) {
        fake_forward(toks, p, s);
        ckpts.push_back(save_checkpoint(s));
    }
    fake_forward(toks, static_cast<std::int64_t>(toks.size()), s);
    cache.insert(toks, &s, std::move(ckpts));
}

// Restore `toks` from the cache and check it equals running the fake forward to the resume
// point from scratch, value for value.
void expect_restores(PrefixCache& cache, const ModelConfig& c,
                     const std::vector<std::int32_t>& toks, std::int64_t want_matched,
                     std::int64_t want_resume) {
    const PrefixCache::Hit hit = cache.lookup(toks);
    EXPECT_EQ(hit.matched, want_matched);
    ASSERT_EQ(hit.resume, want_resume);
    ModelState got = make_state(c, 64);
    cache.restore(toks, hit, got);
    ModelState want = make_state(c, 64);
    fake_forward(toks, hit.resume, want);
    ASSERT_EQ(got.pos, want.pos);
    ASSERT_EQ(got.kv[1].len, want.kv[1].len);
    for (std::int64_t p = 0; p < want.pos; ++p) {
        for (int d = 0; d < 2; ++d) {
            ASSERT_EQ(got.kv[1].key(p, 0)[d], want.kv[1].key(p, 0)[d]) << "key at " << p;
            ASSERT_EQ(got.kv[1].value(p, 0)[d], want.kv[1].value(p, 0)[d]) << "value at " << p;
        }
    }
    for (std::size_t l : {std::size_t{0}, std::size_t{2}}) {
        for (std::int64_t i = 0; i < want.delta[l].s.numel(); ++i) {
            ASSERT_EQ(got.delta[l].s.data()[i], want.delta[l].s.data()[i]) << "layer " << l;
        }
        for (std::int64_t i = 0; i < want.delta[l].conv.numel(); ++i) {
            ASSERT_EQ(got.delta[l].conv.data()[i], want.delta[l].conv.data()[i]) << "layer " << l;
        }
    }
}

TEST(PrefixCache, EmptyCacheMissesEverything) {
    const ModelConfig c = tiny_config();
    PrefixCache cache(c);
    const PrefixCache::Hit hit = cache.lookup(std::vector<std::int32_t>{1, 2, 3});
    EXPECT_EQ(hit.matched, 0);
    EXPECT_EQ(hit.resume, 0);
    EXPECT_EQ(cache.bytes(), 0);
}

TEST(PrefixCache, ResumesAtTheLastCheckpointInsideTheMatch) {
    const ModelConfig c = tiny_config();
    PrefixCache cache(c);
    add(cache, c, {1, 2, 3, 4, 5, 6}, {2, 4, 6});
    expect_restores(cache, c, {1, 2, 3, 4, 9}, 4, 4);        // diverges after a checkpoint
    expect_restores(cache, c, {1, 2, 3, 9}, 3, 2);           // diverges between checkpoints
    expect_restores(cache, c, {1, 2, 3, 4, 5, 6, 7}, 6, 6);  // extends the whole sequence
    expect_restores(cache, c, {1, 2}, 2, 0);  // checkpoint 2 would leave nothing to run
    expect_restores(cache, c, {9, 1, 2}, 0, 0);
}

TEST(PrefixCache, SharesPrefixesAndSplitsEdges) {
    const ModelConfig c = tiny_config();
    PrefixCache cache(c);
    add(cache, c, {1, 2, 3, 4, 5, 6}, {2, 4, 6});
    add(cache, c, {1, 2, 3, 7, 8}, {2, 4, 5});  // 2 is a duplicate; 4 is a different state
    EXPECT_EQ(cache.tokens(), 8);               // 1 2 3 stored once
    EXPECT_EQ(cache.checkpoints(), 5);          // 2, 4, 6 on one branch; 4, 5 on the other
    expect_restores(cache, c, {1, 2, 3, 7, 8, 9}, 5, 5);
    expect_restores(cache, c, {1, 2, 3, 7, 9}, 4, 4);
    expect_restores(cache, c, {1, 2, 3, 4, 5, 9}, 5, 4);
    expect_restores(cache, c, {1, 2, 3, 9}, 3, 2);

    // Bytes: KV is 1 attention layer x (k, v) x 1 head x 2 dims x 4 B = 16 per token.
    // A checkpoint is 2 DeltaNet layers x (s 1x2x2 + conv 1x6) x 4 B = 80.
    EXPECT_EQ(cache.kv_bytes(), 8 * 16);
    EXPECT_EQ(cache.checkpoint_bytes(), 5 * 80);
}

TEST(PrefixCache, InsertingAPrefixOfACachedSequenceAddsNoTokens) {
    const ModelConfig c = tiny_config();
    PrefixCache cache(c);
    add(cache, c, {1, 2, 3, 4, 5, 6}, {6});
    add(cache, c, {1, 2, 3}, {3});  // splits the edge at 3, adds a checkpoint there
    EXPECT_EQ(cache.tokens(), 6);
    EXPECT_EQ(cache.checkpoints(), 2);
    expect_restores(cache, c, {1, 2, 3, 9}, 3, 3);
    expect_restores(cache, c, {1, 2, 3, 4, 5, 6, 0}, 6, 6);
}


// ---- Eviction (metadata-only cache driven by simulate_prefill, end-of-prompt checkpoints) ----

std::vector<std::int32_t> seq(std::int32_t first, std::int32_t len) {
    std::vector<std::int32_t> v;
    for (std::int32_t i = 0; i < len; ++i) v.push_back(first + i);
    return v;
}

std::vector<std::int32_t> plus(std::vector<std::int32_t> v, std::int32_t tok) {
    v.push_back(tok);
    return v;
}

// a5 (resumed once), a6, b5, then c5 arrives with room for 2: LRU drops the old-but-used a5,
// LFU drops the never-used b5.
void run_lru_lfu_sequence(PrefixCache& cache) {
    const CheckpointPolicy end{0, true, false};
    simulate_prefill(cache, end, seq(1, 5));            // t0: a5
    simulate_prefill(cache, end, plus(seq(1, 5), 6));   // t1: resumes a5 (1 hit), saves a6
    simulate_prefill(cache, end, seq(100, 5));          // t2: b5; 3 > 2 evicts a6 (both rules)
    simulate_prefill(cache, end, seq(200, 5));          // t3: c5; 3 > 2 evicts a5 or b5
}

TEST(PrefixCacheEviction, LruDropsTheStalestEvenIfUsed) {
    const ModelConfig c = tiny_config();
    PrefixCache cache(c, PrefixCache::Storage::MetadataOnly);
    cache.set_budget(2 * cache.checkpoint_size(), Eviction::LRU);
    run_lru_lfu_sequence(cache);
    EXPECT_EQ(cache.checkpoints(), 2);
    EXPECT_EQ(cache.evictions(), 2);
    EXPECT_EQ(cache.lookup(plus(seq(1, 5), 9)).resume, 0);    // a5 gone
    EXPECT_EQ(cache.lookup(plus(seq(100, 5), 9)).resume, 5);  // b5 kept
    EXPECT_EQ(cache.lookup(plus(seq(200, 5), 9)).resume, 5);  // c5 kept
}

TEST(PrefixCacheEviction, LfuKeepsTheOneThatWasUsed) {
    const ModelConfig c = tiny_config();
    PrefixCache cache(c, PrefixCache::Storage::MetadataOnly);
    cache.set_budget(2 * cache.checkpoint_size(), Eviction::LFU);
    run_lru_lfu_sequence(cache);
    EXPECT_EQ(cache.checkpoints(), 2);
    EXPECT_EQ(cache.lookup(plus(seq(1, 5), 9)).resume, 5);    // a5 kept (1 hit)
    EXPECT_EQ(cache.lookup(plus(seq(100, 5), 9)).resume, 0);  // b5 gone
    EXPECT_EQ(cache.lookup(plus(seq(200, 5), 9)).resume, 5);
}

// Same hits, but one checkpoint saves 50 tokens and the other 5: utility keeps the 50 even
// though it's older; LRU keeps the newer 5.
TEST(PrefixCacheEviction, UtilityWeighsTheTokensACheckpointSaves) {
    const ModelConfig c = tiny_config();
    const CheckpointPolicy end{0, true, false};
    for (Eviction rule : {Eviction::Utility, Eviction::LRU}) {
        SCOPED_TRACE(eviction_name(rule));
        PrefixCache cache(c, PrefixCache::Storage::MetadataOnly);
        cache.set_budget(cache.checkpoint_size(), rule);
        simulate_prefill(cache, end, seq(1, 50));
        simulate_prefill(cache, end, seq(100, 5));
        const bool kept_long = cache.lookup(plus(seq(1, 50), 0)).resume == 50;
        const bool kept_short = cache.lookup(plus(seq(100, 5), 0)).resume == 5;
        EXPECT_EQ(kept_long, rule == Eviction::Utility);
        EXPECT_EQ(kept_short, rule == Eviction::LRU);
    }
}

// The gap is measured from the nearest checkpoint above on the same path: a checkpoint 2
// tokens past another saves only 2 tokens, so utility drops it before an equally fresh one
// that saves 30.
TEST(PrefixCacheEviction, UtilityGapIsFromTheCheckpointAbove) {
    const ModelConfig c = tiny_config();
    PrefixCache cache(c, PrefixCache::Storage::MetadataOnly);
    cache.set_budget(2 * cache.checkpoint_size(), Eviction::Utility);
    const CheckpointPolicy end{0, true, false};
    simulate_prefill(cache, end, seq(1, 30));           // 30, gap 30
    simulate_prefill(cache, end, plus(seq(1, 30), 31)); // resumes 30 (hit), saves 31: gap 1
    simulate_prefill(cache, end, seq(100, 30));         // gap 30; one must go: the gap-1 one
    EXPECT_EQ(cache.lookup(plus(plus(seq(1, 30), 31), 0)).resume, 30);
    EXPECT_EQ(cache.lookup(plus(seq(100, 30), 0)).resume, 30);
}

TEST(PrefixCacheEviction, NeverExceedsTheBudget) {
    const ModelConfig c = tiny_config();
    for (Eviction rule : {Eviction::LRU, Eviction::LFU, Eviction::Utility}) {
        SCOPED_TRACE(eviction_name(rule));
        PrefixCache cache(c, PrefixCache::Storage::MetadataOnly);
        cache.set_budget(3 * cache.checkpoint_size(), rule);
        const CheckpointPolicy pol{4, true, true};
        for (std::int32_t r = 0; r < 40; ++r) {
            // shared prefixes of a few kinds, with different tails and lengths
            std::vector<std::int32_t> t = seq(1000 * (r % 3), 10 + r % 7);
            t.push_back(5000 + r);
            simulate_prefill(cache, pol, t);
            ASSERT_LE(cache.checkpoint_bytes(), 3 * cache.checkpoint_size()) << "request " << r;
        }
        EXPECT_GT(cache.evictions(), 0);
    }
}

// Without a budget, a metadata-only cache makes the same decisions as one holding data.
TEST(PrefixCacheEviction, MetadataOnlyMatchesDataTree) {
    const ModelConfig c = tiny_config();
    PrefixCache data(c);
    PrefixCache meta(c, PrefixCache::Storage::MetadataOnly);
    add(data, c, {1, 2, 3, 4, 5, 6}, {2, 4, 6});
    add(data, c, {1, 2, 3, 7, 8}, {2, 4, 5});
    for (const auto& [toks, at] : std::vector<std::pair<std::vector<std::int32_t>,
                                                        std::vector<std::int64_t>>>{
             {{1, 2, 3, 4, 5, 6}, {2, 4, 6}}, {{1, 2, 3, 7, 8}, {2, 4, 5}}}) {
        std::vector<StateCheckpoint> ck;
        for (std::int64_t p : at) {
            StateCheckpoint s;
            s.pos = p;
            ck.push_back(std::move(s));
        }
        meta.insert(toks, nullptr, std::move(ck));
    }
    EXPECT_EQ(meta.tokens(), data.tokens());
    EXPECT_EQ(meta.checkpoints(), data.checkpoints());
    EXPECT_EQ(meta.checkpoint_bytes(), data.checkpoint_bytes());
    for (const auto& q : std::vector<std::vector<std::int32_t>>{
             {1, 2, 3, 7, 8, 9}, {1, 2, 3, 7, 9}, {1, 2, 3, 4, 5, 9}, {1, 2, 3, 9}, {9}}) {
        EXPECT_EQ(meta.lookup(q).resume, data.lookup(q).resume);
        EXPECT_EQ(meta.lookup(q).matched, data.lookup(q).matched);
    }
}

}  // namespace
}  // namespace bibbity
