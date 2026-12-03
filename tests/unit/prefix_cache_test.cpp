// PrefixCache's tree logic, without the model: a tiny config and a fake "forward" whose state
// after p tokens is a hash of tokens [0, p). If restore puts back the right KV and the right
// checkpoint, the restored state equals the fake forward run from scratch.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include "loader/config.h"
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
    cache.insert(toks, s, std::move(ckpts));
}

// Restore `toks` from the cache and check it equals running the fake forward to the resume
// point from scratch, value for value.
void expect_restores(const PrefixCache& cache, const ModelConfig& c,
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

}  // namespace
}  // namespace bibbity
