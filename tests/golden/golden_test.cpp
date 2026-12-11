// Golden tests: the C++ engine against the HF fp32 dumps from tools/golden_dump.py.
//
// Two kinds of test:
//   Layers.*   each stage fed the *golden* input, compared with the golden output. Errors
//              can't pile up, so a failure points at one layer and one step.
//   E2E.*      the real forward pass: our own outputs feed the next stage, like inference.
//              Checks every dumped intermediate along the way, the logits, the greedy tokens
//              (prefill once, then decode one token at a time with the state), and
//              bit-identical logits across prefill chunk boundaries.
//
// Which prompts run (ASan and TSan are slow):
//   always:                 Layers.ShortChat; E2E.ShortChat in optimized builds
//   BIBBITY_GOLDEN_ALL=1:   all Layers and E2E for short_chat, code, long_context, plus
//                           Layers.Long4k (only layers 0, 3, 12, 23 are dumped for it)
//   BIBBITY_GOLDEN_4K=1:    E2E.Long4k (3932 tokens, about 1 minute in release)

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

#include "layers/layers.h"
#include "loader/config.h"
#include "loader/npy.h"
#include "loader/safetensors.h"
#include "model/chat.h"
#include "model/forward.h"
#include "model/mtp.h"
#include "model/prefix_prefill.h"
#include "model/speculative.h"
#include "model/weights.h"
#include "ops/ops.h"
#include "research/lossy_checkpoint.h"
#include "runtime/arena.h"
#include "sched/thread_pool.h"
#include "state/prefix_cache.h"
#include "state/state.h"
#include "test_paths.h"

namespace bibbity {
namespace {

// Relative to the largest |value| in the golden array. The NumPy reference reaches ~7e-6
// against these dumps (chained, through all 24 layers); the C++ ops sum in a different
// order. 1e-4 leaves room for that and still catches any real bug (those are 1e-2 or
// worse).
constexpr double kTol = 1e-4;
constexpr std::int32_t kImEnd = 248046;  // <|im_end|>

bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && std::string(v) == "1";
}

struct Model {
    ModelConfig cfg;
    Safetensors st;
    ModelWeights w;
};

// Loaded once per test process (~3 GB fp32). nullptr with `why` set if it fails.
const Model* model(std::string& why) {
    static std::unique_ptr<Model> m;
    static std::string error;
    static bool tried = false;
    if (!tried) {
        tried = true;
        const std::string dir = test::model_dir();
        Result<ModelConfig> cfg = load_config(dir);
        Result<std::string> path =
            cfg ? find_checkpoint(dir) : Result<std::string>(Error{cfg.error()});
        Result<Safetensors> st =
            path ? Safetensors::open(path.value()) : Result<Safetensors>(Error{path.error()});
        if (!st) {
            error = st.error();
        } else {
            Result<ModelWeights> w = load_weights(st.value(), cfg.value());
            if (!w) {
                error = w.error();
            } else {
                m = std::make_unique<Model>(
                    Model{std::move(cfg).value(), std::move(st).value(), std::move(w).value()});
            }
        }
    }
    why = error;
    return m.get();
}

struct Stat {
    double max_abs = 0.0;
    double rel = 0.0;  // max_abs / max |want|
};

Stat compare(ConstTensorView got, const Tensor& want) {
    EXPECT_EQ(got.numel(), want.numel());
    Stat s;
    double scale = 0.0;
    const std::int64_t n = std::min(got.numel(), want.numel());
    for (std::int64_t i = 0; i < n; ++i) {
        const double e =
            std::fabs(static_cast<double>(got.data()[i]) - static_cast<double>(want.data()[i]));
        s.max_abs = std::isnan(e) ? INFINITY : std::max(s.max_abs, e);
        scale = std::max(scale, std::fabs(static_cast<double>(want.data()[i])));
    }
    s.rel = s.max_abs / (scale > 0 ? scale : 1.0);
    return s;
}

// One prompt's golden directory: loads arrays, records stages, stops at the first failure.
class Golden {
  public:
    explicit Golden(std::string name) : dir_(test::golden_dir() + "/" + std::move(name)) {}

    const std::string& dir() const { return dir_; }
    bool has(const std::string& key) const {
        return std::filesystem::exists(dir_ + "/" + key + ".npy");
    }

    Tensor load(const std::string& key) {
        Result<Tensor> t = load_npy_f32(dir_ + "/" + key + ".npy");
        if (!t) {
            ADD_FAILURE() << t.error();
            return Tensor({1});
        }
        return std::move(t).value();
    }

    std::vector<std::int32_t> ids(const std::string& key) {
        Result<std::vector<std::int32_t>> v = load_npy_i32(dir_ + "/" + key + ".npy");
        EXPECT_TRUE(v.ok()) << (v.ok() ? "" : v.error());
        return v.ok() ? std::move(v).value() : std::vector<std::int32_t>{};
    }

    // Record a stage; false at the first one out of tolerance (reported with the log so far).
    bool check(const std::string& stage, ConstTensorView got, const Tensor& want) {
        if (failed_) return false;
        const Stat s = compare(got, want);
        worst_ = std::max(worst_, s.rel);
        char line[160];
        std::snprintf(line, sizeof(line), "  %-24s max|err| %.3e  rel %.2e\n", stage.c_str(),
                      s.max_abs, s.rel);
        log_ += line;
        if (!(s.rel <= kTol)) {
            ADD_FAILURE() << "first divergence: " << stage << " (rel " << s.rel << " > " << kTol
                          << ")\n"
                          << log_;
            failed_ = true;
            return false;
        }
        return true;
    }

    double worst() const { return worst_; }
    bool failed() const { return failed_; }

  private:
    std::string dir_;
    std::string log_;
    double worst_ = 0.0;
    bool failed_ = false;
};

// Common setup: skip without files, load the model.
const Model* setup(const std::string& name) {
    const std::string gdir = test::golden_dir() + "/" + name;
    if (!std::filesystem::exists(gdir + "/manifest.json") ||
        !std::filesystem::exists(test::model_dir() + "/config.json")) {
        return nullptr;
    }
    std::string why;
    const Model* m = model(why);
    EXPECT_NE(m, nullptr) << "model failed to load: " << why;
    return m;
}

#define BIBBITY_GOLDEN_SETUP(name, m)                                                 \
    BIBBITY_SKIP_UNLESS_EXISTS(test::golden_dir() + "/" + (name) + "/manifest.json"); \
    BIBBITY_SKIP_UNLESS_EXISTS(test::model_dir() + "/config.json");                   \
    const Model* m = setup(name);                                                     \
    ASSERT_NE(m, nullptr)

std::int64_t argmax_of(const Tensor& t) {
    return std::max_element(t.data(), t.data() + t.numel()) - t.data();
}

// ---------------------------------------------------------------------------
// Layers: each stage in isolation, golden input in, golden output compared.
// ---------------------------------------------------------------------------

void layers_test(const std::string& name) {
    BIBBITY_GOLDEN_SETUP(name, m);
    const ModelConfig& c = m->cfg;
    Golden G(name);
    const std::vector<std::int32_t> ids = G.ids("tokens");
    const auto T = static_cast<std::int64_t>(ids.size());
    std::vector<std::int64_t> positions(static_cast<std::size_t>(T));
    std::iota(positions.begin(), positions.end(), 0);

    Tensor x({T, c.hidden});
    ops::embedding(m->w.embed, ids, x.view());
    ASSERT_EQ(compare(x.view(), G.load("embed")).max_abs, 0.0) << "embedding must be exact";

    Tensor out({T, c.hidden});
    ModelState st = make_state(c, T);  // fresh caches and states, one per layer
    Arena arena(layers::layer_arena_floats(c, T, T));
    int checked = 0;
    for (std::int64_t l = 0; l < c.n_layers(); ++l) {
        char tag[16];
        std::snprintf(tag, sizeof(tag), "layer_%02lld", static_cast<long long>(l));
        const std::string p = tag;
        if (!G.has(p + ".in")) continue;  // long prompts dump only some layers
        const LayerWeights& lw = m->w.layers[static_cast<std::size_t>(l)];
        const Tensor in = G.load(p + ".in");
        const Tensor mixer_in = G.load(p + ".mixer_in");
        const Tensor mixer = G.load(p + ".mixer");
        const Tensor mlp_in = G.load(p + ".mlp_in");

        ops::rmsnorm_1p(in.view(), lw.input_norm.view(), c.rms_eps, out.view());
        if (!G.check(p + ".input_norm", out.view(), mixer_in)) return;

        if (lw.type == LayerType::Attention) {
            layers::attention_forward(lw.attn, c, mixer_in.view(), positions,
                                      st.kv[static_cast<std::size_t>(l)], out.view(), arena);
            if (!G.check(p + ".attention", out.view(), mixer)) return;
        } else {
            layers::deltanet_forward(lw.delta, c, mixer_in.view(),
                                     st.delta[static_cast<std::size_t>(l)], out.view(), arena);
            if (!G.check(p + ".deltanet", out.view(), mixer)) return;
        }

        Tensor h({T, c.hidden});
        ops::add(in.view(), mixer.view(), h.view());
        ops::rmsnorm_1p(h.view(), lw.post_norm.view(), c.rms_eps, out.view());
        if (!G.check(p + ".post_norm", out.view(), mlp_in)) return;

        layers::ffn(lw.mlp, mlp_in.view(), out.view(), arena);
        if (!G.check(p + ".ffn", out.view(), G.load(p + ".mlp"))) return;
        ++checked;
    }
    std::printf(
        "[golden layers] %s: %lld tokens, %d layers, every stage within %.0e (worst rel %.2e)\n",
        name.c_str(), static_cast<long long>(T), checked, kTol, G.worst());
}

// ---------------------------------------------------------------------------
// E2E: the real forward pass, then greedy decoding from the same state.
// ---------------------------------------------------------------------------

// Max error of final_norm by token position, in 8 buckets: does error grow along the
// sequence (the DeltaNet state carries it forward)?
void print_error_by_position(ConstTensorView got, const Tensor& want, std::int64_t hidden) {
    const std::int64_t T = want.numel() / hidden;
    const std::int64_t buckets = std::min<std::int64_t>(8, T);
    std::printf("  final_norm max|err| by position:");
    for (std::int64_t b = 0; b < buckets; ++b) {
        const std::int64_t t0 = b * T / buckets;
        const std::int64_t t1 = (b + 1) * T / buckets;
        double e = 0.0;
        for (std::int64_t i = t0 * hidden; i < t1 * hidden; ++i) {
            e = std::max(e, std::fabs(static_cast<double>(got.data()[i]) - want.data()[i]));
        }
        std::printf(" [%lld-%lld) %.1e", static_cast<long long>(t0), static_cast<long long>(t1), e);
    }
    std::printf("\n");
}

void e2e_test(const std::string& name) {
    BIBBITY_GOLDEN_SETUP(name, m);
    const ModelConfig& c = m->cfg;
    Golden G(name);
    const std::vector<std::int32_t> ids = G.ids("tokens");
    const std::vector<std::int32_t> want_greedy = G.ids("greedy");
    const auto T = static_cast<std::int64_t>(ids.size());

    // Prefill, checking every intermediate the dump has against our own chained values.
    const std::int64_t ctx = T + static_cast<std::int64_t>(want_greedy.size());
    ModelState state = make_state(c, ctx);
    Workspace ws = make_workspace(c, T, ctx);  // one chunk: the observer sees whole-prompt arrays
    Tensor logits({c.vocab});
    forward(m->w, c, ids, state, ws, logits.view(), [&](std::string_view key, ConstTensorView v) {
        const std::string k(key);
        if (!G.has(k)) return;
        const Tensor want = G.load(k);
        G.check(k, v, want);
        if (k == "final_norm") print_error_by_position(v, want, c.hidden);
    });
    ASSERT_FALSE(G.failed());
    const Tensor want_logits = G.load("logits");
    G.check("logits", logits.view(), want_logits);
    ASSERT_EQ(argmax(logits.view()), argmax_of(want_logits)) << "next token differs from HF";

    // Greedy: decode one token at a time from the prefill's state. HF's dump keeps going
    // after <|im_end|>; compare up to and including the first one.
    std::vector<std::int32_t> got;
    const auto end = std::find(want_greedy.begin(), want_greedy.end(), kImEnd);
    const auto n_want = static_cast<std::int64_t>(
        end == want_greedy.end() ? want_greedy.size() : (end - want_greedy.begin()) + 1);
    while (static_cast<std::int64_t>(got.size()) < n_want) {
        got.push_back(argmax(logits.view()));
        if (static_cast<std::int64_t>(got.size()) == n_want) break;
        const std::int32_t one[] = {got.back()};
        forward(m->w, c, one, state, ws, logits.view());
    }
    const std::vector<std::int32_t> want(want_greedy.begin(), want_greedy.begin() + n_want);
    EXPECT_EQ(got, want) << "greedy tokens differ from HF";
    std::printf("[golden e2e] %s: %lld tokens, chained worst rel %.2e, greedy %zu tokens %s\n",
                name.c_str(), static_cast<long long>(T), G.worst(), got.size(),
                got == want ? "identical to HF" : "DIFFER");
}

// Prefill of n tokens vs prefill of n-k then k single-token decodes. Decode goes through the
// GEMV and prefill through the GEMM, which sum in different orders, so the test allows fp32
// noise: logits within 1e-4 of the largest logit, same argmax.
TEST(E2E, PrefillThenDecodeEqualsRecompute) {
#ifndef NDEBUG
    if (!env_on("BIBBITY_GOLDEN_ALL"))
        GTEST_SKIP() << "slow under sanitizers; runs in optimized builds";
#endif
    BIBBITY_GOLDEN_SETUP(std::string("short_chat"), m);
    const ModelConfig& c = m->cfg;
    Golden G("short_chat");
    const std::vector<std::int32_t> ids = G.ids("tokens");
    const std::size_t n = ids.size();
    const std::size_t k = 3;

    const auto ctx = static_cast<std::int64_t>(n);
    ModelState full = make_state(c, ctx);
    Workspace ws = make_workspace(c, kDefaultChunk, ctx);
    Tensor a({c.vocab});
    forward(m->w, c, ids, full, ws, a.view());

    ModelState inc = make_state(c, ctx);
    Tensor b({c.vocab});
    forward(m->w, c, std::span(ids).first(n - k), inc, ws, b.view());
    for (std::size_t i = n - k; i < n; ++i) {
        forward(m->w, c, std::span(ids).subspan(i, 1), inc, ws, b.view());
    }
    EXPECT_EQ(inc.pos, full.pos);
    float scale = 0.0f;
    float worst = 0.0f;
    for (std::int64_t i = 0; i < c.vocab; ++i) {
        scale = std::max(scale, std::abs(a.data()[i]));
        worst = std::max(worst, std::abs(a.data()[i] - b.data()[i]));
    }
    EXPECT_LE(worst, 1e-4f * scale) << "largest logit difference";
    EXPECT_EQ(argmax(a.view()), argmax(b.view()));
    std::printf("[prefill vs decode] worst logit diff %.2e (largest logit %.2f)\n",
                static_cast<double>(worst), static_cast<double>(scale));
}

// A prompt in 5-token chunks vs one chunk: the state carries between chunks exactly as
// between decode steps, so the logits must be equal bit for bit. The prefill matmul must
// keep the same summation order per row across both chunk sizes.
TEST(E2E, ChunkedPrefillEqualsOneChunk) {
#ifndef NDEBUG
    if (!env_on("BIBBITY_GOLDEN_ALL"))
        GTEST_SKIP() << "slow under sanitizers; runs in optimized builds";
#endif
    BIBBITY_GOLDEN_SETUP(std::string("short_chat"), m);
    const ModelConfig& c = m->cfg;
    Golden G("short_chat");
    const std::vector<std::int32_t> ids = G.ids("tokens");
    const auto ctx = static_cast<std::int64_t>(ids.size());
    Tensor a({c.vocab});
    Tensor b({c.vocab});
    {
        ModelState st = make_state(c, ctx);
        Workspace ws = make_workspace(c, ctx, ctx);
        forward(m->w, c, ids, st, ws, a.view());
    }
    {
        ModelState st = make_state(c, ctx);
        Workspace ws = make_workspace(c, 5, ctx);  // 24 tokens = 5 + 5 + 5 + 5 + 4
        forward(m->w, c, ids, st, ws, b.view());
    }
    for (std::int64_t i = 0; i < c.vocab; ++i) {
        ASSERT_EQ(a.data()[i], b.data()[i]) << "logit " << i;
    }
}

void expect_same_decode_state(const ModelState& got, const ModelState& want);

void expect_prefill_bits_equal(const ModelState& a, const ModelState& b, ConstTensorView logits_a,
                               const Tensor& logits_b) {
    EXPECT_EQ(std::memcmp(logits_a.data(), logits_b.data(),
                          static_cast<std::size_t>(logits_a.numel()) * sizeof(float)), 0)
        << "logits (max absolute difference " << compare(logits_a, logits_b).max_abs << ")";
    expect_same_decode_state(a, b);
}

TEST(E2E, ChunkedPrefillWithSingletonTailEqualsOneChunk) {
#ifndef NDEBUG
    if (!env_on("BIBBITY_GOLDEN_ALL"))
        GTEST_SKIP() << "slow under sanitizers; runs in optimized builds";
#endif
    BIBBITY_GOLDEN_SETUP(std::string("short_chat"), m);
    const ModelConfig& c = m->cfg;
    const std::vector<std::int32_t> ids = Golden("short_chat").ids("tokens");
    ASSERT_GT(ids.size(), 2u);
    const auto ctx = static_cast<std::int64_t>(ids.size());
    ModelState full = make_state(c, ctx);
    Workspace full_ws = make_workspace(c, ctx, ctx);
    Tensor a({c.vocab});
    Tensor b({c.vocab});
    prefill(m->w, c, ids, full, full_ws, a.view());
    for (const std::int64_t chunk : {ctx - 1, std::int64_t{1}}) {
        SCOPED_TRACE(::testing::Message() << "chunk size " << chunk);
        ModelState split = make_state(c, ctx);
        Workspace split_ws = make_workspace(c, chunk, ctx);
        prefill(m->w, c, ids, split, split_ws, b.view());
        expect_prefill_bits_equal(split, full, b.view(), a);
    }
}

TEST(E2E, SingletonAbsorbAfterRewindMatchesColdPrefill) {
#ifndef NDEBUG
    if (!env_on("BIBBITY_GOLDEN_ALL"))
        GTEST_SKIP() << "slow under sanitizers; runs in optimized builds";
#endif
    BIBBITY_GOLDEN_SETUP(std::string("short_chat"), m);
    const ModelConfig& c = m->cfg;
    const std::vector<std::int32_t> ids = Golden("short_chat").ids("tokens");
    ASSERT_GT(ids.size(), 2u);
    const auto ctx = static_cast<std::int64_t>(ids.size());
    ModelState cold = make_state(c, ctx);
    Workspace ws = make_workspace(c, ctx, ctx);
    Tensor logits({c.vocab});
    prefill(m->w, c, ids, cold, ws, logits.view());
    for (const Drafter drafter : {Drafter::PromptLookup, Drafter::Both}) {
        if (drafter == Drafter::Both && !m->w.mtp) continue;
        SCOPED_TRACE(drafter_name(drafter));
        SpeculativeDecoder decoder(m->w, c, ctx, 3, Rollback::Replay, DraftLength::Fixed, drafter);
        decoder.prefill(std::span(ids).first(ids.size() - 1));
        decoder.save_mark();
        decoder.absorb(std::span(ids).last(1));
        decoder.rewind_to_mark();
        decoder.absorb(std::span(ids).last(1));
        expect_prefill_bits_equal(decoder.state(), cold, decoder.logits(), logits);
    }
}

// The bf16 model (weights borrowed from the mmap) against the fp32 model (widened at load):
// bf16 widens to fp32 exactly and every bf16 kernel keeps the fp32 kernels' summation order,
// so prefill and decode logits must be equal bit for bit. Loads a second, fp32 copy (3 GB).
TEST(E2E, Bf16EqualsFp32) {
#ifndef NDEBUG
    if (!env_on("BIBBITY_GOLDEN_ALL"))
        GTEST_SKIP() << "slow under sanitizers; runs in optimized builds";
#endif
    BIBBITY_GOLDEN_SETUP(std::string("short_chat"), m);
    const ModelConfig& c = m->cfg;
    ASSERT_EQ(m->w.embed.format(), WeightFormat::BF16) << "the shared model should load bf16";
    Result<ModelWeights> f32 = load_weights(m->st, c, WeightFormat::F32);
    ASSERT_TRUE(f32.ok()) << f32.error();
    ASSERT_EQ(f32.value().embed.format(), WeightFormat::F32);

    Golden G("short_chat");
    const std::vector<std::int32_t> ids = G.ids("tokens");
    const auto ctx = static_cast<std::int64_t>(ids.size()) + 4;
    ModelState sa = make_state(c, ctx);
    ModelState sb = make_state(c, ctx);
    Workspace ws = make_workspace(c, kDefaultChunk, ctx);
    Tensor a({c.vocab});
    Tensor b({c.vocab});
    std::vector<std::int32_t> step(ids);
    for (int i = 0; i < 5; ++i) {  // the prefill, then 4 decode steps
        forward(m->w, c, step, sa, ws, a.view());
        forward(f32.value(), c, step, sb, ws, b.view());
        for (std::int64_t v = 0; v < c.vocab; ++v) {
            ASSERT_EQ(a.data()[v], b.data()[v]) << "step " << i << ", logit " << v;
        }
        step = {argmax(a.view())};
    }
}

// A request served from the prefix cache gets exactly the logits it would get from
// scratch, at prefill and for the decode steps after it. Requests built from the
// long_context prompt: one cached, one that diverges between checkpoints (and saves one at
// its branch point), one that extends the first (resumes at its end-of-prompt checkpoint),
// and one that resumes at the branch checkpoint.
TEST(E2E, PrefixCacheEqualsFromScratch) {
#ifndef NDEBUG
    if (!env_on("BIBBITY_GOLDEN_ALL"))
        GTEST_SKIP() << "slow under sanitizers; runs in optimized builds";
#endif
    BIBBITY_GOLDEN_SETUP(std::string("long_context"), m);
    const ModelConfig& c = m->cfg;
    Golden G("long_context");
    const std::vector<std::int32_t> ids = G.ids("tokens");
    ASSERT_GE(ids.size(), 600u);
    auto span = [&](std::size_t a, std::size_t b) {
        return std::vector<std::int32_t>(ids.begin() + static_cast<std::ptrdiff_t>(a),
                                         ids.begin() + static_cast<std::ptrdiff_t>(b));
    };
    std::vector<std::int32_t> diverged = span(0, 300);
    const std::vector<std::int32_t> tail = span(500, 600);
    diverged.insert(diverged.end(), tail.begin(), tail.end());
    // r3 repeats r2's first 300 tokens with a new tail: resumes at the branch checkpoint
    // r2 saved at 300.
    std::vector<std::int32_t> again = span(0, 300);
    const std::vector<std::int32_t> tail2 = span(400, 450);
    again.insert(again.end(), tail2.begin(), tail2.end());
    const std::vector<std::vector<std::int32_t>> requests = {span(0, 400), diverged, ids, again};
    const std::int64_t want_resume[] = {0, 256, 400, 300};

    const auto ctx = static_cast<std::int64_t>(ids.size()) + 4;
    Workspace ws = make_workspace(c, kDefaultChunk, ctx);
    PrefixCache cache(c);
    const CheckpointPolicy policy{128, true, true};
    for (std::size_t r = 0; r < requests.size(); ++r) {
        SCOPED_TRACE(::testing::Message() << "request " << r);
        ModelState sa = make_state(c, ctx);
        ModelState sb = make_state(c, ctx);
        Tensor a({c.vocab});
        Tensor b({c.vocab});
        const PrefillStats st =
            prefill_with_cache(m->w, c, &cache, policy, requests[r], sa, ws, a.view());
        EXPECT_EQ(st.resumed, want_resume[r]);
        forward(m->w, c, requests[r], sb, ws, b.view());  // from scratch
        for (int step = 0; step < 4; ++step) {
            for (std::int64_t v = 0; v < c.vocab; ++v) {
                ASSERT_EQ(a.data()[v], b.data()[v]) << "step " << step << ", logit " << v;
            }
            const std::int32_t next[] = {argmax(a.view())};
            forward(m->w, c, next, sa, ws, a.view());
            forward(m->w, c, next, sb, ws, b.view());
        }
    }
    std::printf("[prefix cache] %lld tokens, %lld checkpoints, %.1f MB KV + %.1f MB checkpoints\n",
                static_cast<long long>(cache.tokens()), static_cast<long long>(cache.checkpoints()),
                static_cast<double>(cache.kv_bytes()) / 1e6,
                static_cast<double>(cache.checkpoint_bytes()) / 1e6);
}

TEST(E2E, PrefixCacheWithSingletonSuffixEqualsFromScratch) {
#ifndef NDEBUG
    if (!env_on("BIBBITY_GOLDEN_ALL"))
        GTEST_SKIP() << "slow under sanitizers; runs in optimized builds";
#endif
    BIBBITY_GOLDEN_SETUP(std::string("short_chat"), m);
    const ModelConfig& c = m->cfg;
    const std::vector<std::int32_t> ids = Golden("short_chat").ids("tokens");
    ASSERT_GT(ids.size(), 2u);
    const auto ctx = static_cast<std::int64_t>(ids.size());
    PrefixCache cache(c);
    const CheckpointPolicy policy{0, true, false};
    Workspace ws = make_workspace(c, ctx, ctx);
    Tensor a({c.vocab});
    Tensor b({c.vocab});
    ModelState prefix = make_state(c, ctx);
    prefill_with_cache(m->w, c, &cache, policy, std::span(ids).first(ids.size() - 1),
                       prefix, ws, a.view());
    ModelState resumed = make_state(c, ctx);
    const PrefillStats stats =
        prefill_with_cache(m->w, c, &cache, policy, ids, resumed, ws, a.view());
    ASSERT_EQ(stats.resumed, ctx - 1);
    ASSERT_EQ(stats.computed, 1);
    ModelState cold = make_state(c, ctx);
    prefill(m->w, c, ids, cold, ws, b.view());
    expect_prefill_bits_equal(resumed, cold, a.view(), b);
}

// The eviction sweep runs on a metadata-only cache without the model. That's only valid if
// it makes exactly the decisions a real cache does: same requests, same budget (tight enough
// to evict), same stats for every request, same evictions.
TEST(E2E, PrefixCacheSimulationMatchesReal) {
#ifndef NDEBUG
    if (!env_on("BIBBITY_GOLDEN_ALL"))
        GTEST_SKIP() << "slow under sanitizers; runs in optimized builds";
#endif
    BIBBITY_GOLDEN_SETUP(std::string("long_context"), m);
    const ModelConfig& c = m->cfg;
    Golden G("long_context");
    const std::vector<std::int32_t> ids = G.ids("tokens");
    auto span = [&](std::size_t a, std::size_t b) {
        return std::vector<std::int32_t>(ids.begin() + static_cast<std::ptrdiff_t>(a),
                                         ids.begin() + static_cast<std::ptrdiff_t>(b));
    };
    auto join = [](std::vector<std::int32_t> a, const std::vector<std::int32_t>& b) {
        a.insert(a.end(), b.begin(), b.end());
        return a;
    };
    const auto sys = span(0, 150);
    const std::vector<std::vector<std::int32_t>> requests = {
        join(sys, span(200, 260)), join(sys, span(300, 340)), span(400, 520),
        join(join(sys, span(200, 260)), span(520, 560)), join(sys, span(350, 380)),
        span(400, 560)};
    const CheckpointPolicy policy{64, true, true};

    for (Eviction rule : {Eviction::LRU, Eviction::Utility}) {
        SCOPED_TRACE(eviction_name(rule));
        PrefixCache real(c);
        PrefixCache sim(c, PrefixCache::Storage::MetadataOnly);
        real.set_budget(3 * real.checkpoint_size(), rule);
        sim.set_budget(3 * sim.checkpoint_size(), rule);
        Workspace ws = make_workspace(c, kDefaultChunk, 600);
        Tensor logits({c.vocab});
        std::int64_t resumed = 0;
        for (std::size_t r = 0; r < requests.size(); ++r) {
            SCOPED_TRACE(::testing::Message() << "request " << r);
            ModelState st = make_state(c, 600);
            const PrefillStats a =
                prefill_with_cache(m->w, c, &real, policy, requests[r], st, ws, logits.view());
            const PrefillStats b = simulate_prefill(sim, policy, requests[r]);
            EXPECT_EQ(a.matched, b.matched);
            EXPECT_EQ(a.resumed, b.resumed);
            EXPECT_EQ(a.computed, b.computed);
            EXPECT_EQ(a.saved, b.saved);
            EXPECT_EQ(real.checkpoints(), sim.checkpoints());
            resumed += a.resumed;
        }
        EXPECT_GT(resumed, 0) << "some requests should resume from the cache";
        EXPECT_GT(real.evictions(), 0) << "the budget should force evictions";
        EXPECT_EQ(real.evictions(), sim.evictions());
        EXPECT_EQ(real.tokens(), sim.tokens());
    }
}

TEST(Layers, DeltaNetIsExactAcrossThreadCounts) {
    BIBBITY_GOLDEN_SETUP(std::string("short_chat"), m);
    const ModelConfig& c = m->cfg;
    const Tensor in = Golden("short_chat").load("layer_00.mixer_in");
    const std::int64_t T = in.shape(0);
    ASSERT_GT(T, 1);
    ASSERT_EQ(c.layers.front(), LayerType::DeltaNet);

    ModelState serial = make_state(c, T);
    ModelState parallel = make_state(c, T);
    enable_recurrence_log(serial, T - 1);  // exercise ring wraparound
    enable_recurrence_log(parallel, T - 1);
    Tensor serial_out({T, c.hidden});
    Tensor parallel_out({T, c.hidden});
    Arena arena(layers::layer_arena_floats(c, T, T));
    const DeltaNetWeights& w = m->w.layers.front().delta;

    const int saved_threads = sched::pool().size();
    sched::set_threads(1);
    layers::deltanet_forward(w, c, in.view(), serial.delta.front(), serial_out.view(), arena);
    sched::set_threads(10);
    layers::deltanet_forward(w, c, in.view(), parallel.delta.front(), parallel_out.view(), arena);
    sched::set_threads(saved_threads);

    const DeltaNetState& a = serial.delta.front();
    const DeltaNetState& b = parallel.delta.front();
    const auto same_bits = [](const Tensor& x, const Tensor& y) {
        const auto bytes = static_cast<std::size_t>(x.numel()) * sizeof(float);
        return x.numel() == y.numel() && std::memcmp(x.data(), y.data(), bytes) == 0;
    };
    EXPECT_TRUE(same_bits(serial_out, parallel_out)) << "layer output";
    EXPECT_TRUE(same_bits(a.s, b.s)) << "recurrent state";
    EXPECT_TRUE(same_bits(a.conv, b.conv)) << "convolution state";
    EXPECT_TRUE(same_bits(a.log, b.log)) << "recurrence log";
    EXPECT_TRUE(same_bits(a.conv_log, b.conv_log)) << "convolution log";
    EXPECT_EQ(a.logged, T);
    EXPECT_EQ(b.logged, T);
}

// Replaying a head's logged recurrence inputs from zero rebuilds its state. When the log
// reaches back to position 0, that's the same updates in the same order as the layer ran,
// so every one of the 288 head states must come back bit for bit. Also checks that the log
// changes nothing about the forward pass itself.
TEST(E2E, RecurrenceReplayIsExact) {
    BIBBITY_GOLDEN_SETUP(std::string("short_chat"), m);
    const ModelConfig& c = m->cfg;
    Golden G("short_chat");
    const std::vector<std::int32_t> ids = G.ids("tokens");
    const auto T = static_cast<std::int64_t>(ids.size());
    Workspace ws = make_workspace(c, kDefaultChunk, T);
    Tensor plain_logits({c.vocab});
    Tensor logged_logits({c.vocab});
    ModelState plain = make_state(c, T);
    forward(m->w, c, ids, plain, ws, plain_logits.view());
    ModelState logged = make_state(c, T);
    enable_recurrence_log(logged, 64);
    forward(m->w, c, ids, logged, ws, logged_logits.view());
    for (std::int64_t v = 0; v < c.vocab; ++v) {
        ASSERT_EQ(plain_logits.data()[v], logged_logits.data()[v]) << "the log changed logit " << v;
    }

    ModelState rebuilt = clone_state(logged);
    HeadHorizons every(static_cast<std::size_t>(c.n_layers()));
    for (std::size_t l = 0; l < every.size(); ++l) {
        if (c.layers[l] == LayerType::DeltaNet) {
            every[l].assign(static_cast<std::size_t>(c.lin_v_heads), 1.0);
        }
    }
    replay_heads(rebuilt, heads_with_horizon_at_most(every, 1.0), 64, false);
    for (std::size_t l = 0; l < rebuilt.delta.size(); ++l) {
        const Tensor& want = logged.delta[l].s;
        const Tensor& got = rebuilt.delta[l].s;
        for (std::int64_t i = 0; i < want.numel(); ++i) {
            ASSERT_EQ(got.data()[i], want.data()[i]) << "layer " << l << ", element " << i;
        }
    }
}

void expect_same_decode_state(const ModelState& got, const ModelState& want) {
    ASSERT_EQ(got.pos, want.pos);
    for (std::size_t l = 0; l < got.delta.size(); ++l) {
        if (got.delta[l].s.empty()) {
            ASSERT_EQ(got.kv[l].len, want.kv[l].len) << "layer " << l;
            const auto row = static_cast<std::size_t>(got.kv[l].head_dim()) * sizeof(float);
            for (std::int64_t p = 0; p < got.kv[l].len; ++p) {
                for (std::int64_t h = 0; h < got.kv[l].kv_heads(); ++h) {
                    ASSERT_EQ(std::memcmp(got.kv[l].key(p, h), want.kv[l].key(p, h), row), 0)
                        << "key, layer " << l << ", pos " << p;
                    ASSERT_EQ(std::memcmp(got.kv[l].value(p, h), want.kv[l].value(p, h), row), 0)
                        << "value, layer " << l << ", pos " << p;
                }
            }
            continue;
        }
        const DeltaNetState& a = got.delta[l];
        const DeltaNetState& b = want.delta[l];
        ASSERT_EQ(std::memcmp(a.s.data(), b.s.data(),
                              static_cast<std::size_t>(a.s.numel()) * sizeof(float)), 0)
            << "DeltaNet state, layer " << l;
        ASSERT_EQ(std::memcmp(a.conv.data(), b.conv.data(),
                              static_cast<std::size_t>(a.conv.numel()) * sizeof(float)), 0)
            << "conv state, layer " << l;
    }
}

// Speculative decoding verifies drafts with exactly the arithmetic of one-token decode steps
// and rolls the state back exactly, so it must produce greedy's tokens, and end in greedy's
// state bit for bit: every DeltaNet matrix, conv row and KV entry. Both rollbacks, two
// draft lengths, two prompts; the drafts must actually get accepted and rejected.
TEST(E2E, SpeculativeEqualsGreedy) {
#ifndef NDEBUG
    if (!env_on("BIBBITY_GOLDEN_ALL"))
        GTEST_SKIP() << "slow under sanitizers; runs in optimized builds";
#endif
    BIBBITY_GOLDEN_SETUP(std::string("code"), m);
    const ModelConfig& c = m->cfg;
    constexpr std::int64_t kNew = 48;
    std::int64_t drafted = 0;
    std::int64_t accepted = 0;
    std::int64_t rollbacks = 0;
    for (const char* prompt_name : {"code", "long_context"}) {
        Golden G(prompt_name);
        const std::vector<std::int32_t> prompt = G.ids("tokens");
        const auto ctx = static_cast<std::int64_t>(prompt.size()) + kNew + 8;

        // Greedy reference: prefill, then one-token steps.
        Workspace ws = make_workspace(c, kDefaultChunk, ctx);
        Tensor logits({c.vocab});
        ModelState greedy_state = make_state(c, ctx);
        prefill(m->w, c, prompt, greedy_state, ws, logits.view());
        std::vector<std::int32_t> greedy;
        while (static_cast<std::int64_t>(greedy.size()) < kNew) {
            greedy.push_back(argmax(logits.view()));
            if (greedy.back() == kImEnd || static_cast<std::int64_t>(greedy.size()) == kNew) break;
            const std::int32_t one[] = {greedy.back()};
            forward(m->w, c, one, greedy_state, ws, logits.view());
        }

        struct Config {
            Rollback rb;
            std::int64_t k;
            DraftLength len;
            Drafter drafter;
        };
        constexpr Drafter kLookup = Drafter::PromptLookup;
        const Config configs[] = {{Rollback::Recompute, 4, DraftLength::Fixed, kLookup},
                                  {Rollback::Recompute, 7, DraftLength::Fixed, kLookup},
                                  {Rollback::Replay, 4, DraftLength::Fixed, kLookup},
                                  {Rollback::Replay, 7, DraftLength::Fixed, kLookup},
                                  {Rollback::Replay, 7, DraftLength::Adaptive, kLookup},
                                  {Rollback::Recompute, 3, DraftLength::Fixed, Drafter::Mtp},
                                  {Rollback::Replay, 3, DraftLength::Fixed, Drafter::Mtp},
                                  {Rollback::Replay, 7, DraftLength::Adaptive, Drafter::Both}};
        for (const Config& cfg : configs) {
            if (cfg.drafter != kLookup && !m->w.mtp) continue;
            {
                const Rollback rb = cfg.rb;
                const std::int64_t k = cfg.k;
                SCOPED_TRACE(::testing::Message()
                             << prompt_name << ", " << drafter_name(cfg.drafter) << ", "
                             << rollback_name(rb) << ", k " << k
                             << (cfg.len == DraftLength::Adaptive ? " adaptive" : ""));
                SpeculativeDecoder spec(m->w, c, ctx, k, rb, cfg.len, cfg.drafter);
                spec.prefill(prompt);
                const std::vector<std::int32_t> got = spec.generate(kNew, kImEnd);
                ASSERT_EQ(got, greedy);
                drafted += spec.stats().drafted;
                accepted += spec.stats().accepted;
                rollbacks += spec.stats().rollbacks;

                ASSERT_NO_FATAL_FAILURE(expect_same_decode_state(spec.state(), greedy_state));
            }
        }
    }
    EXPECT_GT(accepted, 0) << "no draft was ever accepted: the test didn't exercise anything";
    EXPECT_GT(drafted, accepted) << "no draft was ever rejected";
    EXPECT_GT(rollbacks, 0) << "rollback wasn't exercised";
}

void expect_speculative_stop(const Model& m, bool stop_at_eos) {
    // "Copy this list verbatim and output only the list: red green blue yellow orange
    // purple black white." The assistant prefix ends in "red", so the first greedy
    // token (" green") matches the list and lookup drafts the next four colors.
    const std::vector<std::int32_t> prompt = {
        248045, 846, 198, 11762, 411, 1103, 2652, 52907, 321, 2468, 1132, 279, 1103, 25,
        2438, 5983, 6105, 13358, 18016, 24142, 3565, 4022, 13, 248046, 198,
        248045, 74455, 198, 248068, 271, 248069, 271, 1114,
    };
    constexpr std::int64_t kNew = 5;
    constexpr std::int64_t kDraft = kNew - 1;
    const auto ctx = static_cast<std::int64_t>(prompt.size()) + kNew;
    const ModelConfig& c = m.cfg;
    std::int32_t eos = kImEnd;
    if (stop_at_eos) {
        const auto full = generate_greedy(m.w, c, prompt, kNew, kImEnd);
        ASSERT_EQ(full.size(), kNew);
        eos = full[2];  // the second draft token, with matching drafts still to follow
    }

    Workspace ws = make_workspace(c, kDefaultChunk, ctx);
    Tensor logits({c.vocab});
    ModelState want = make_state(c, ctx);
    prefill(m.w, c, prompt, want, ws, logits.view());
    std::vector<std::int32_t> greedy;
    while (static_cast<std::int64_t>(greedy.size()) < kNew) {
        greedy.push_back(argmax(logits.view()));
        if (greedy.back() == eos || static_cast<std::int64_t>(greedy.size()) == kNew) break;
        const std::int32_t one[] = {greedy.back()};
        forward(m.w, c, one, want, ws, logits.view());
    }
    ASSERT_EQ(greedy.size(), stop_at_eos ? 3 : kNew);
    auto context = prompt;
    context.insert(context.end(), greedy.begin(), greedy.end());

    // Fixed length picks lookup when it matches. Enable MTP when available to also check
    // that only the absorbed tokens enter its cache and pending buffer.
    const Drafter drafter = m.w.mtp ? Drafter::Both : Drafter::PromptLookup;
    for (Rollback rollback : {Rollback::Recompute, Rollback::Replay}) {
        SCOPED_TRACE(rollback_name(rollback));
        SpeculativeDecoder spec(m.w, c, ctx, kDraft, rollback, DraftLength::Fixed, drafter);
        spec.prefill(prompt);
        std::vector<std::int32_t> streamed;
        const auto out = spec.generate(kNew, eos, [&](std::int32_t id) { streamed.push_back(id); });
        EXPECT_EQ(out, greedy);
        EXPECT_EQ(streamed, greedy);
        EXPECT_EQ(spec.stats().verifies, 1);
        EXPECT_EQ(spec.stats().drafted, kDraft);
        EXPECT_EQ(spec.stats().accepted, kDraft);
        EXPECT_EQ(spec.stats().mtp_drafted, 0);
        EXPECT_EQ(spec.context(), context);
        if (m.w.mtp) EXPECT_EQ(spec.mtp_cache().len + spec.mtp_pending(), want.pos);
        expect_same_decode_state(spec.state(), want);
        const auto bytes = static_cast<std::size_t>(c.vocab) * sizeof(float);
        EXPECT_EQ(std::memcmp(spec.logits().data(), logits.data(), bytes), 0);
    }
}

TEST(E2E, SpeculativeStopsInsideAcceptedDraftAtEos) {
    BIBBITY_GOLDEN_SETUP(std::string("short_chat"), m);
    expect_speculative_stop(*m, true);
}

TEST(E2E, SpeculativeStopsWhenAcceptedDraftFillsBudget) {
    BIBBITY_GOLDEN_SETUP(std::string("short_chat"), m);
    expect_speculative_stop(*m, false);
}

// The MTP drafter's bookkeeping: after a speculative run its cache must hold exactly what the
// block computes over the final sequence in one batch (row i: hidden state i, token i + 1),
// and nothing from rejected or chained drafts. Verify-pass hidden states come from the
// small-batch GEMV and the batch from the GEMM, so equal within tolerance, not bits; a row
// from a wrong position or a dropped draft would be off by far more.
TEST(E2E, MtpDraftCacheEqualsBatch) {
#ifndef NDEBUG
    if (!env_on("BIBBITY_GOLDEN_ALL"))
        GTEST_SKIP() << "slow under sanitizers; runs in optimized builds";
#endif
    BIBBITY_GOLDEN_SETUP(std::string("code"), m);
    if (!m->w.mtp) GTEST_SKIP() << "no MTP block in this checkpoint";
    const ModelConfig& c = m->cfg;
    const std::vector<std::int32_t> prompt = Golden("code").ids("tokens");
    constexpr std::int64_t kNew = 64;
    const auto ctx = static_cast<std::int64_t>(prompt.size()) + kNew + 8;
    SpeculativeDecoder spec(m->w, c, ctx, 3, Rollback::Replay, DraftLength::Fixed, Drafter::Mtp);
    spec.prefill(prompt);
    const std::vector<std::int32_t> got = spec.generate(kNew, kImEnd);
    ASSERT_GT(spec.stats().mtp_accepted, 0);
    ASSERT_LT(spec.stats().mtp_accepted, spec.stats().mtp_drafted) << "no rejection exercised";

    const std::int64_t T = spec.state().pos;
    const KVCache& got_kv = spec.mtp_cache();
    ASSERT_EQ(got_kv.len + spec.mtp_pending(), T);
    const std::vector<std::int32_t>& seq = spec.context();  // T absorbed + the last token
    ASSERT_GE(static_cast<std::int64_t>(seq.size()), T);

    ModelState st = make_state(c, T);
    Workspace ws = make_workspace(c, kDefaultChunk, T);
    Tensor logits({c.vocab});
    Tensor hidden({T, c.hidden});
    forward_hidden(m->w, c, std::span<const std::int32_t>(seq.data(), static_cast<std::size_t>(T)),
                   st, ws, logits.view(), hidden.view());
    const std::int64_t N = got_kv.len;
    KVCache want = make_kv_cache(c, N);
    Tensor out({N, c.hidden});
    mtp_forward(m->w, c, hidden.view().slice(0, N),
                std::span<const std::int32_t>(seq.data() + 1, static_cast<std::size_t>(N)), want,
                ws, out.view());
    double num = 0;
    double den = 0;
    for (std::int64_t p = 0; p < N; ++p) {
        for (std::int64_t h = 0; h < want.kv_heads(); ++h) {
            for (std::int64_t i = 0; i < want.head_dim(); ++i) {
                for (const auto& [a, b] : {std::pair{got_kv.key(p, h)[i], want.key(p, h)[i]},
                                           std::pair{got_kv.value(p, h)[i], want.value(p, h)[i]}}) {
                    const float diff = std::abs(a - b);
                    ASSERT_TRUE(std::isfinite(a) && std::isfinite(b) && std::isfinite(diff))
                        << "non-finite cache comparison at pos " << p << ", head " << h
                        << ", dimension " << i;
                    num = std::max(num, static_cast<double>(diff));
                    den = std::max(den, static_cast<double>(std::abs(b)));
                }
            }
        }
    }
    const double rel = num / den;
    std::printf("[mtp draft] %lld cache rows after %zu tokens (%lld of %lld MTP drafts "
                "accepted): rel %.2e vs one batch\n",
                static_cast<long long>(N), got.size(),
                static_cast<long long>(spec.stats().mtp_accepted),
                static_cast<long long>(spec.stats().mtp_drafted), rel);
    EXPECT_LE(rel, kTol);
}

// Index just past the last "<|im_start|>assistant\n" (248045 74455 198) in ids.
std::int64_t assistant_header_end(std::span<const std::int32_t> ids) {
    for (std::int64_t i = static_cast<std::int64_t>(ids.size()) - 3; i >= 0; --i) {
        const auto u = static_cast<std::size_t>(i);
        if (ids[u] == 248045 && ids[u + 1] == 74455 && ids[u + 2] == 198) return i + 3;
    }
    return 0;
}

// Greedy reply to `prompt`, computed from scratch with one-token decode steps.
std::vector<std::int32_t> greedy_from_scratch(const Model& m, std::span<const std::int32_t> prompt,
                                              std::int64_t max_new) {
    const auto ctx = static_cast<std::int64_t>(prompt.size()) + max_new;
    ModelState st = make_state(m.cfg, ctx);
    Workspace ws = make_workspace(m.cfg, kDefaultChunk, ctx);
    Tensor logits({m.cfg.vocab});
    forward(m.w, m.cfg, prompt, st, ws, logits.view());
    std::vector<std::int32_t> out;
    while (static_cast<std::int64_t>(out.size()) < max_new) {
        out.push_back(argmax(logits.view()));
        if (out.back() == kImEnd || static_cast<std::int64_t>(out.size()) == max_new) break;
        const std::int32_t one[] = {out.back()};
        forward(m.w, m.cfg, one, st, ws, logits.view());
    }
    return out;
}

// A chat turn reuses what earlier turns computed, but its reply must be exactly the one you'd
// get from the whole conversation computed from scratch. Three turns: a first one; a second
// whose conversation re-renders the first reply (diverging right after the assistant header,
// as Qwen's template does), which resumes from the snapshot there; and a third that extends
// exactly what the state holds, which just continues. With prompt-lookup drafts, and with the
// MTP block too, whose cache has to follow the session back to the snapshot.
void chat_turns(const Model& mm, Drafter drafter);

TEST(E2E, ChatTurnEqualsFromScratch) {
#ifndef NDEBUG
    if (!env_on("BIBBITY_GOLDEN_ALL"))
        GTEST_SKIP() << "slow under sanitizers; runs in optimized builds";
#endif
    BIBBITY_GOLDEN_SETUP(std::string("short_chat"), m);
    for (const Drafter drafter : {Drafter::PromptLookup, Drafter::Both}) {
        if (drafter != Drafter::PromptLookup && !m->w.mtp) continue;
        SCOPED_TRACE(drafter_name(drafter));
        chat_turns(*m, drafter);
    }
}

void chat_turns(const Model& mm, Drafter drafter) {
    const Model* m = &mm;
    constexpr std::int64_t kNew = 24;
    const std::vector<std::int32_t> p1 = Golden("short_chat").ids("tokens");
    const std::vector<std::int32_t> question = Golden("code").ids("tokens");
    ChatSession chat(m->w, m->cfg, 1024, std::nullopt, drafter);
    std::vector<std::int32_t> streamed;
    auto keep = [&](std::int32_t t) { streamed.push_back(t); };

    // Turn 1.
    const std::int64_t h1 = assistant_header_end(p1);
    const TurnStats t1 = chat.turn(p1, h1, kNew, kImEnd, keep);
    const std::vector<std::int32_t> r1 = streamed;
    EXPECT_EQ(r1, greedy_from_scratch(*m, p1, kNew));
    EXPECT_EQ(t1.reused, 0);

    // Turn 2: history up to the first header, the first reply (without its end token, as a
    // re-render would place it), then a new user turn and header.
    std::vector<std::int32_t> p2(p1.begin(), p1.begin() + h1);
    p2.insert(p2.end(), r1.begin(), r1.end() - (r1.back() == kImEnd ? 1 : 0));
    p2.insert(p2.end(), question.begin(), question.end());
    streamed.clear();
    const TurnStats t2 = chat.turn(p2, assistant_header_end(p2), kNew, kImEnd, keep);
    const std::vector<std::int32_t> r2 = streamed;
    EXPECT_EQ(r2, greedy_from_scratch(*m, p2, kNew));
    EXPECT_EQ(t2.reused, h1) << "should resume at the first turn's header";

    // Turn 3: everything the state absorbed (p2 + r2 minus its last token), then more.
    std::vector<std::int32_t> p3 = p2;
    p3.insert(p3.end(), r2.begin(), r2.end());
    p3.insert(p3.end(), question.begin(), question.end());
    streamed.clear();
    const TurnStats t3 = chat.turn(p3, assistant_header_end(p3), kNew, kImEnd, keep);
    EXPECT_EQ(streamed, greedy_from_scratch(*m, p3, kNew));
    EXPECT_EQ(t3.reused, static_cast<std::int64_t>(p2.size() + r2.size()) - 1)
        << "should just continue from what the state holds";
}

// ---------------------------------------------------------------------------
// MTP block. Transformers doesn't run it, so its golden output comes from the NumPy reference
// fed HF's own final_norm rows (tools/golden_dump.py).
// ---------------------------------------------------------------------------

void mtp_test(const std::string& name) {
    BIBBITY_GOLDEN_SETUP(name, m);
    BIBBITY_SKIP_UNLESS_EXISTS(test::golden_dir() + "/" + name + "/mtp.npy");
    const ModelConfig& c = m->cfg;
    ASSERT_TRUE(m->w.mtp.has_value()) << "the checkpoint should have an MTP block";
    Golden G(name);
    const std::vector<std::int32_t> ids = G.ids("tokens");
    const auto N = static_cast<std::int64_t>(ids.size()) - 1;  // row i: final_norm[i], ids[i+1]
    const Tensor final_norm = G.load("final_norm");
    const ConstTensorView hidden = final_norm.view().slice(0, N);
    const std::span<const std::int32_t> next(ids.data() + 1, static_cast<std::size_t>(N));

    // Every row in one call, against the reference.
    KVCache cache = make_kv_cache(c, N);
    Workspace ws = make_workspace(c, kDefaultChunk, N);
    Tensor out({N, c.hidden});
    mtp_forward(m->w, c, hidden, next, cache, ws, out.view());
    EXPECT_EQ(cache.len, N);
    ASSERT_TRUE(G.check("mtp", out.view(), G.load("mtp")));

    // As decoding will feed it: the first half as a batch (the prompt), then one row at a
    // time. The GEMM and the GEMV sum in different orders: equal within tolerance, not bits.
    KVCache cache2 = make_kv_cache(c, N);
    Tensor out2({N, c.hidden});
    const std::int64_t half = N / 2;
    const auto sub = [&](std::int64_t a, std::int64_t b) {
        return next.subspan(static_cast<std::size_t>(a), static_cast<std::size_t>(b - a));
    };
    mtp_forward(m->w, c, hidden.slice(0, half), sub(0, half), cache2, ws,
                out2.view().slice(0, half));
    for (std::int64_t i = half; i < N; ++i) {
        mtp_forward(m->w, c, hidden.slice(i, i + 1), sub(i, i + 1), cache2, ws,
                    out2.view().slice(i, i + 1));
    }
    const Stat s = compare(out2.view(), out);
    EXPECT_LE(s.rel, kTol) << "row by row differs from one batch";
    std::printf("[golden mtp] %s: %lld rows within %.0e of the reference (rel %.2e); row by "
                "row vs batch rel %.2e\n",
                name.c_str(), static_cast<long long>(N), kTol, G.worst(), s.rel);
}

TEST(Layers, MtpShortChat) {
    mtp_test("short_chat");
}

TEST(Layers, MtpLongContext) {
    if (!env_on("BIBBITY_GOLDEN_ALL"))
        GTEST_SKIP() << "set BIBBITY_GOLDEN_ALL=1 (scripts/check_all.sh does)";
    mtp_test("long_context");
}

// The block as a draft, end to end: over a real greedy reply (engine hidden states, engine
// MTP, the tied output layer), how often its guess for position i + 2 is the main model's
// greedy token there. ~72% on chat replies in tools/mtp_study.py; a wiring mistake (hidden
// before the final norm, inputs swapped) drops it to 64% or ~0%.
TEST(E2E, MtpGuessesMatchGreedy) {
#ifndef NDEBUG
    if (!env_on("BIBBITY_GOLDEN_ALL"))
        GTEST_SKIP() << "slow under sanitizers; runs in optimized builds";
#endif
    BIBBITY_GOLDEN_SETUP(std::string("code"), m);
    const ModelConfig& c = m->cfg;
    Golden G("code");
    std::vector<std::int32_t> seq = G.ids("tokens");
    const auto L = static_cast<std::int64_t>(seq.size());
    const std::vector<std::int32_t> reply = generate_greedy(m->w, c, seq, 96, kImEnd);
    seq.insert(seq.end(), reply.begin(), reply.end());
    const auto T = static_cast<std::int64_t>(seq.size());

    ModelState st = make_state(c, T);
    Workspace ws = make_workspace(c, kDefaultChunk, T);
    Tensor logits({c.vocab});
    Tensor hidden({T, c.hidden});
    forward_hidden(m->w, c, seq, st, ws, logits.view(), hidden.view());

    const std::int64_t N = T - 1;
    KVCache cache = make_kv_cache(c, N);
    Tensor out({N, c.hidden});
    mtp_forward(m->w, c, hidden.view().slice(0, N),
                std::span<const std::int32_t>(seq.data() + 1, static_cast<std::size_t>(N)), cache,
                ws, out.view());
    int hits = 0;
    int cut_hits = 0;
    int total = 0;
    Tensor row({1, c.vocab});
    Tensor scratch({c.vocab + 1});
    constexpr std::int64_t kCut = 32768;
    for (std::int64_t i = L - 2; i + 2 < T; ++i) {  // targets inside the reply
        ops::linear(out.view().slice(i, i + 1), m->w.embed, row.view());
        const std::int32_t full = argmax(row.view());
        const std::int32_t want = seq[static_cast<std::size_t>(i + 2)];
        hits += full == want ? 1 : 0;
        // The draft head: over every id it must be the full argmax; cut to the first 32K ids
        // plus end-of-turn it must agree whenever the full argmax is one of those.
        const ConstTensorView y = out.view().row(i);
        ASSERT_EQ(mtp_draft_token(m->w, y, c.vocab, -1, scratch.view()), full);
        const std::int32_t cut = mtp_draft_token(m->w, y, kCut, kImEnd, scratch.view());
        ASSERT_TRUE(cut < kCut || cut == kImEnd);
        if (full < kCut || full == kImEnd) ASSERT_EQ(cut, full);
        cut_hits += cut == want ? 1 : 0;
        ++total;
    }
    const double rate = static_cast<double>(hits) / total;
    std::printf("[mtp] code reply: %d of %d guesses equal the greedy token (%.1f%%); %d with the "
                "draft head cut to 32K ids\n",
                hits, total, 100 * rate, cut_hits);
    EXPECT_GE(rate, 0.5) << "the MTP block should guess most greedy tokens";
    EXPECT_GE(cut_hits, hits * 3 / 4) << "the 32K draft head should keep most hits";
}

TEST(Layers, ShortChat) {
    layers_test("short_chat");
}

TEST(Layers, Code) {
    if (!env_on("BIBBITY_GOLDEN_ALL"))
        GTEST_SKIP() << "set BIBBITY_GOLDEN_ALL=1 (scripts/check_all.sh does)";
    layers_test("code");
}

TEST(Layers, LongContext) {
    if (!env_on("BIBBITY_GOLDEN_ALL"))
        GTEST_SKIP() << "set BIBBITY_GOLDEN_ALL=1 (scripts/check_all.sh does)";
    layers_test("long_context");
}

TEST(Layers, Long4k) {
    if (!env_on("BIBBITY_GOLDEN_ALL"))
        GTEST_SKIP() << "set BIBBITY_GOLDEN_ALL=1 (scripts/check_all.sh does)";
    layers_test("long_4k");
}

TEST(E2E, ShortChat) {
#ifndef NDEBUG
    if (!env_on("BIBBITY_GOLDEN_ALL"))
        GTEST_SKIP() << "slow under sanitizers; runs in optimized builds";
#endif
    e2e_test("short_chat");
}

TEST(E2E, Code) {
    if (!env_on("BIBBITY_GOLDEN_ALL"))
        GTEST_SKIP() << "set BIBBITY_GOLDEN_ALL=1 (scripts/check_all.sh does)";
    e2e_test("code");
}

TEST(E2E, LongContext) {
    if (!env_on("BIBBITY_GOLDEN_ALL"))
        GTEST_SKIP() << "set BIBBITY_GOLDEN_ALL=1 (scripts/check_all.sh does)";
    e2e_test("long_context");
}

TEST(E2E, Long4k) {
    if (!env_on("BIBBITY_GOLDEN_4K"))
        GTEST_SKIP() << "set BIBBITY_GOLDEN_4K=1 (~1 min in release)";
    e2e_test("long_4k");
}

TEST(E2E, SampledChatResetMatchesFreshSession) {
    BIBBITY_GOLDEN_SETUP(std::string("short_chat"), m);
    const std::vector<std::int32_t> prompt = Golden("short_chat").ids("tokens");
    const std::int64_t header_end = assistant_header_end(prompt);
    const SamplingParams sampling = qwen_recommended(42);
    ChatSession reused(m->w, m->cfg, 256, sampling);
    ChatSession fresh(m->w, m->cfg, 256, sampling);
    auto reply = [&](ChatSession& chat) {
        std::vector<std::int32_t> tokens;
        chat.turn(prompt, header_end, 8, kImEnd,
                  [&](std::int32_t token) { tokens.push_back(token); });
        return tokens;
    };

    ASSERT_FALSE(reply(reused).empty());
    reused.reset();
    const auto expected = reply(fresh);
    EXPECT_EQ(reply(reused), expected);
}

}  // namespace
}  // namespace bibbity
