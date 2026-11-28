// Golden harness (FR-25): every implemented stage of the C++ engine against the HF fp32
// dumps from tools/golden_dump.py.
//
// Each stage is fed the *golden* input and compared with the golden output, so errors
// can't pile up from earlier stages: a failure points at one layer and one step. Reports
// the first stage outside tolerance, with its max errors.
//
// Stages checked (M3): embedding; per layer: input norm, attention mixer (attention layers),
// post-attention norm, FFN; final norm; last-position logits. DeltaNet mixers come at M4.
//
// Prompts: short_chat (24 tokens) always; code and long_context (36 / 634) only with
// BIBBITY_GOLDEN_ALL=1: naive kernels make the long one take minutes, more under ASan.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "layers/layers.h"
#include "loader/config.h"
#include "loader/npy.h"
#include "loader/safetensors.h"
#include "model/weights.h"
#include "ops/ops.h"
#include "test_paths.h"

namespace bibbity {
namespace {

// Relative to the largest |value| in the golden array. The M2 NumPy reference reached
// ~7e-6 against these dumps; the C++ naive ops sum in a different order. 1e-4 leaves
// room for that and still catches any real bug (those are 1e-2 or worse).
constexpr double kTol = 1e-4;

struct Model {
    ModelConfig cfg;
    Safetensors st;
    ModelWeights w;
};

// Loaded once per test process (~3 GB fp32). nullptr with `why` set if unavailable.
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
    for (std::int64_t i = 0; i < want.numel(); ++i) {
        const double g = got.data()[i];
        const double w = want.data()[i];
        const double e = std::fabs(g - w);
        s.max_abs = std::isnan(e) ? INFINITY : std::max(s.max_abs, e);
        scale = std::max(scale, std::fabs(w));
    }
    s.rel = s.max_abs / (scale > 0 ? scale : 1.0);
    return s;
}

class Harness {
  public:
    explicit Harness(std::string dir) : dir_(std::move(dir)) {}

    Tensor golden(const std::string& name) {
        Result<Tensor> t = load_npy_f32(dir_ + "/" + name + ".npy");
        if (!t) {
            ADD_FAILURE() << t.error();
            return Tensor({1});
        }
        return std::move(t).value();
    }

    // Record a stage. Returns false (and stops the run) at the first one out of tolerance.
    bool check(const std::string& stage, ConstTensorView got, const Tensor& want) {
        const Stat s = compare(got, want);
        worst_ = std::max(worst_, s.rel);
        char line[160];
        std::snprintf(line, sizeof(line), "  %-26s max|err| %.3e  rel %.2e", stage.c_str(),
                      s.max_abs, s.rel);
        log_ += line;
        log_ += '\n';
        if (!(s.rel <= kTol)) {
            ADD_FAILURE() << "first divergence: " << stage << " (rel " << s.rel << " > " << kTol
                          << ")\n"
                          << log_;
            return false;
        }
        return true;
    }

    double worst() const { return worst_; }

  private:
    std::string dir_;
    std::string log_;
    double worst_ = 0.0;
};

void run_prompt(const std::string& name) {
    const std::string gdir = test::golden_dir() + "/" + name;
    BIBBITY_SKIP_UNLESS_EXISTS(gdir + "/manifest.json");
    BIBBITY_SKIP_UNLESS_EXISTS(test::model_dir() + "/config.json");
    std::string why;
    const Model* m = model(why);
    ASSERT_NE(m, nullptr) << "model failed to load: " << why;
    const ModelConfig& c = m->cfg;
    Harness H(gdir);

    Result<std::vector<std::int32_t>> ids = load_npy_i32(gdir + "/tokens.npy");
    ASSERT_TRUE(ids.ok()) << ids.error();
    const auto T = static_cast<std::int64_t>(ids.value().size());
    std::vector<std::int64_t> positions(static_cast<std::size_t>(T));
    std::iota(positions.begin(), positions.end(), 0);

    // Embedding: a row copy, so it must match bit for bit.
    Tensor x({T, c.hidden});
    ops::embedding(m->w.embed.view(), ids.value(), x.view());
    {
        const Tensor want = H.golden("embed");
        const Stat s = compare(x.view(), want);
        ASSERT_EQ(s.max_abs, 0.0) << "embedding must be exact";
    }

    Tensor out({T, c.hidden});
    for (std::int64_t l = 0; l < c.n_layers(); ++l) {
        const LayerWeights& lw = m->w.layers[static_cast<std::size_t>(l)];
        char tag[16];
        std::snprintf(tag, sizeof(tag), "layer_%02lld", static_cast<long long>(l));
        const std::string p = tag;
        const Tensor in = H.golden(p + ".in");
        const Tensor mixer_in = H.golden(p + ".mixer_in");
        const Tensor mixer = H.golden(p + ".mixer");
        const Tensor mlp_in = H.golden(p + ".mlp_in");

        ops::rmsnorm_1p(in.view(), lw.input_norm.view(), c.rms_eps, out.view());
        if (!H.check(p + ".input_norm", out.view(), mixer_in)) return;

        if (lw.type == LayerType::Attention) {
            layers::attention_prefill(lw.attn, c, mixer_in.view(), positions, out.view());
            if (!H.check(p + ".attention", out.view(), mixer)) return;
        }

        // Residual after the mixer, then the post-attention norm.
        Tensor h({T, c.hidden});
        ops::add(in.view(), mixer.view(), h.view());
        ops::rmsnorm_1p(h.view(), lw.post_norm.view(), c.rms_eps, out.view());
        if (!H.check(p + ".post_norm", out.view(), mlp_in)) return;

        layers::ffn(lw.mlp, mlp_in.view(), out.view());
        if (!H.check(p + ".ffn", out.view(), H.golden(p + ".mlp"))) return;
    }

    // Final norm on the last layer's output, then logits for the last position (tied).
    const std::string last = "layer_" + std::to_string(c.n_layers() - 1);
    Tensor h({T, c.hidden});
    ops::add(H.golden(last + ".in").view(), H.golden(last + ".mixer").view(), h.view());
    ops::add(h.view(), H.golden(last + ".mlp").view(), h.view());
    ops::rmsnorm_1p(h.view(), m->w.final_norm.view(), c.rms_eps, out.view());
    const Tensor final_norm = H.golden("final_norm");
    if (!H.check("final_norm", out.view(), final_norm)) return;

    Tensor logits({c.vocab});
    ops::matvec(m->w.embed.view(), final_norm.view().row(T - 1), logits.view());
    const Tensor want_logits = H.golden("logits");
    if (!H.check("logits", logits.view(), want_logits)) return;

    // Same next token as HF.
    const float* g = logits.data();
    const float* w = want_logits.data();
    std::int64_t top_g = 0;
    std::int64_t top_w = 0;
    for (std::int64_t i = 1; i < c.vocab; ++i) {
        top_g = g[i] > g[top_g] ? i : top_g;
        top_w = w[i] > w[top_w] ? i : top_w;
    }
    EXPECT_EQ(top_g, top_w) << "next token differs from HF";
    std::printf(
        "[golden] %s: %lld tokens, every stage within %.0e (worst rel %.2e), next token %lld\n",
        name.c_str(), static_cast<long long>(T), kTol, H.worst(), static_cast<long long>(top_g));
}

bool all_prompts() {
    const char* env = std::getenv("BIBBITY_GOLDEN_ALL");
    return env != nullptr && std::string(env) == "1";
}

TEST(Golden, ShortChat) {
    run_prompt("short_chat");
}

TEST(Golden, Code) {
    if (!all_prompts()) GTEST_SKIP() << "set BIBBITY_GOLDEN_ALL=1 (scripts/check_all.sh does)";
    run_prompt("code");
}

TEST(Golden, LongContext) {
    if (!all_prompts()) GTEST_SKIP() << "set BIBBITY_GOLDEN_ALL=1 (scripts/check_all.sh does)";
    run_prompt("long_context");
}

}  // namespace
}  // namespace bibbity
