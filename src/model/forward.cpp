#include "model/forward.h"

#include <algorithm>
#include <cstdio>
#include <optional>
#include <string>

#include "layers/layers.h"
#include "ops/ops.h"
#include "research/int4.h"
#include "runtime/check.h"
#include "runtime/trace.h"

namespace bibbity {

namespace {

std::string layer_tag(std::int64_t l, const char* stage) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "layer_%02lld.%s", static_cast<long long>(l), stage);
    return buf;
}

// One chunk of at most ws.max_chunk tokens through every layer. Writes the final-norm
// output of the chunk's last token into `last_normed` and of every token into `all_normed`
// ([T, hidden]), each only if non-empty (both owned by the caller), and releases everything
// else it took from the arena.
void forward_chunk(const ModelWeights& w, const ModelConfig& c, std::span<const std::int32_t> ids,
                   ModelState& state, Workspace& ws, TensorView last_normed,
                   TensorView all_normed, const Observer& observe) {
    const auto T = static_cast<std::int64_t>(ids.size());
    Arena& arena = ws.arena;
    const Arena::Mark mark = arena.mark();
    // Building tag strings would allocate, so only when someone is watching.
    auto see = [&](std::int64_t l, const char* stage, ConstTensorView v) {
        if (observe) observe(l < 0 ? std::string(stage) : layer_tag(l, stage), v);
    };

    const std::span<const std::int64_t> positions(ws.positions.data(), static_cast<std::size_t>(T));
    for (std::int64_t t = 0; t < T; ++t) {
        ws.positions[static_cast<std::size_t>(t)] = state.pos + t;
    }

    const TensorView h = arena.alloc({T, c.hidden});  // the residual stream
    const TensorView x = arena.alloc({T, c.hidden});  // normed input to a sublayer
    const TensorView y = arena.alloc({T, c.hidden});  // sublayer output
    {
        BIBBITY_TRACE("embed", T * c.hidden * 4 * 2);
        ops::embedding(w.embed, ids, h);
    }
    see(-1, "embed", h);

    for (std::int64_t l = 0; l < c.n_layers(); ++l) {
        const auto li = static_cast<std::size_t>(l);
        const LayerWeights& lw = w.layers[li];
        see(l, "in", h);
        {
            BIBBITY_TRACE("norm", 3 * T * c.hidden * 4);
            ops::rmsnorm_1p(h, lw.input_norm.view(), c.rms_eps, x);
        }
        see(l, "mixer_in", x);
        if (lw.type == LayerType::Attention) {
            layers::attention_forward(lw.attn, c, x, positions, state.kv[li], y, arena);
        } else {
            layers::deltanet_forward(lw.delta, c, x, state.delta[li], y, arena);
        }
        see(l, "mixer", y);
        {
            BIBBITY_TRACE("norm", 3 * T * c.hidden * 4);
            ops::add(h, y, h);  // residual
            ops::rmsnorm_1p(h, lw.post_norm.view(), c.rms_eps, x);
        }
        see(l, "mlp_in", x);
        layers::ffn(lw.mlp, x, y, arena);
        see(l, "mlp", y);
        ops::add(h, y, h);  // residual
    }
    {
        BIBBITY_TRACE("norm", 3 * T * c.hidden * 4);
        ops::rmsnorm_1p(h, w.final_norm.view(), c.rms_eps, x);
    }
    see(-1, "final_norm", x);
    if (all_normed.data() != nullptr) {
        std::copy_n(x.data(), T * c.hidden, all_normed.data());
    }
    if (last_normed.data() != nullptr) {
        std::copy_n(x.data() + (T - 1) * c.hidden, c.hidden, last_normed.data());
    }
    state.pos += T;
    arena.release(mark);
}

}  // namespace

Workspace make_workspace(const ModelConfig& c, std::int64_t max_chunk, std::int64_t max_context) {
    BIBBITY_CHECK(max_chunk > 0 && max_context > 0, "make_workspace: sizes must be > 0");
    Workspace ws;
    ws.max_chunk = max_chunk;
    ws.max_context = max_context;
    ws.positions.assign(static_cast<std::size_t>(max_chunk), 0);
    // h, x, y for a chunk, the final-norm rows (one, or up to kSmallBatchMax for
    // forward_verify), plus the biggest layer's temporaries.
    const std::int64_t floats = 3 * max_chunk * c.hidden + ops::kSmallBatchMax * c.hidden + 8 * 32 +
                                layers::layer_arena_floats(c, max_chunk, max_context);
    ws.arena = Arena(floats);
    return ws;
}

namespace {

// `hidden`, if non-empty, gets every token's final-norm row.
void forward_impl(const ModelWeights& w, const ModelConfig& c, std::span<const std::int32_t> ids,
                  ModelState& state, Workspace& ws, TensorView logits, TensorView hidden,
                  const Observer& observe, bool is_prefill) {
    const auto T = static_cast<std::int64_t>(ids.size());
    BIBBITY_CHECK(T > 0, "forward: no tokens");
    BIBBITY_CHECK(logits.rank() == 1 && logits.shape(0) == c.vocab && logits.is_contiguous(),
                  "forward: logits must be [vocab]");
    BIBBITY_CHECK(state.pos + T <= ws.max_context, "forward: past the workspace's max context");
    BIBBITY_CHECK(!observe || T <= ws.max_chunk,
                  "forward: an observer needs the call to fit in one chunk");

    const Arena::Mark mark = ws.arena.mark();
    const TensorView last = ws.arena.alloc({c.hidden});
    if (hidden.data() != nullptr) {
        BIBBITY_CHECK(hidden.rank() == 2 && hidden.shape(0) == T && hidden.shape(1) == c.hidden,
                      "forward: hidden must be [T, hidden]");
    }
    std::optional<ops::LinearScope> prefill_scope;
    if (is_prefill) prefill_scope.emplace(ops::LinearScope::Mode::Prefill);
    for (std::int64_t start = 0; start < T; start += ws.max_chunk) {
        const std::int64_t n = std::min(ws.max_chunk, T - start);
        const TensorView rows =
            hidden.data() == nullptr ? TensorView() : hidden.slice(start, start + n);
        forward_chunk(w, c,
                      ids.subspan(static_cast<std::size_t>(start), static_cast<std::size_t>(n)),
                      state, ws, last, rows, observe);
    }
    {
        // Tied output layer: logits = embed · h_last. The embedding table is [vocab, hidden],
        // already the [out, in] layout matvec wants. A third of all decode bytes, so it goes
        // through the fast GEMV like every other decode-shaped product.
        BIBBITY_TRACE("lm_head", w.embed.bytes());
        if (w.embed.format() == WeightFormat::W4A8) {
            w.embed.packed().project(last.data(), logits.data(), 1, 0, c.vocab);
        } else if (w.embed.format() == WeightFormat::BF16) {
            ops::matvec_bf16(w.embed.bf16(), last, logits);
        } else {
            ops::matvec_fast(w.embed.f32(), last, logits);
        }
    }
    ws.arena.release(mark);
}

}  // namespace

void forward(const ModelWeights& w, const ModelConfig& c, std::span<const std::int32_t> ids,
             ModelState& state, Workspace& ws, TensorView logits, const Observer& observe) {
    forward_impl(w, c, ids, state, ws, logits, TensorView(), observe, ids.size() > 1);
}

void prefill(const ModelWeights& w, const ModelConfig& c, std::span<const std::int32_t> ids,
             ModelState& state, Workspace& ws, TensorView logits, const Observer& observe) {
    forward_impl(w, c, ids, state, ws, logits, TensorView(), observe, true);
}

void forward_hidden(const ModelWeights& w, const ModelConfig& c,
                    std::span<const std::int32_t> ids, ModelState& state, Workspace& ws,
                    TensorView logits, TensorView hidden) {
    forward_impl(w, c, ids, state, ws, logits, hidden, {}, ids.size() > 1);
}

void prefill_hidden(const ModelWeights& w, const ModelConfig& c,
                    std::span<const std::int32_t> ids, ModelState& state, Workspace& ws,
                    TensorView logits, TensorView hidden) {
    forward_impl(w, c, ids, state, ws, logits, hidden, {}, true);
}

void forward_verify(const ModelWeights& w, const ModelConfig& c,
                    std::span<const std::int32_t> ids, ModelState& state, Workspace& ws,
                    TensorView logits, TensorView hidden) {
    const auto T = static_cast<std::int64_t>(ids.size());
    BIBBITY_CHECK(T > 0 && T <= ops::kSmallBatchMax && T <= ws.max_chunk,
                  "forward_verify: 1 to kSmallBatchMax tokens, within the workspace's chunk");
    BIBBITY_CHECK(logits.rank() == 2 && logits.shape(0) == T && logits.shape(1) == c.vocab,
                  "forward_verify: logits must be [T, vocab]");
    BIBBITY_CHECK(state.pos + T <= ws.max_context, "forward: past the workspace's max context");
    const ops::SmallBatchScope one_token_arithmetic;
    const Arena::Mark mark = ws.arena.mark();
    const TensorView normed = ws.arena.alloc({T, c.hidden});
    forward_chunk(w, c, ids, state, ws, TensorView(), normed, {});
    {
        BIBBITY_TRACE("lm_head", w.embed.bytes());
        ops::linear(normed, w.embed, logits);
    }
    if (hidden.data() != nullptr) {
        BIBBITY_CHECK(hidden.rank() == 2 && hidden.shape(0) >= T && hidden.shape(1) == c.hidden,
                      "forward_verify: hidden must be [>= T, hidden]");
        std::copy_n(normed.data(), T * c.hidden, hidden.data());
    }
    ws.arena.release(mark);
}

std::int32_t argmax(ConstTensorView logits) {
    // The best value stays in a register. Reading p[best] each iteration instead makes every
    // step wait for the previous one's load: 0.37 ms over 248K logits instead of 0.11.
    const float* p = logits.data();
    float best_v = p[0];
    std::int64_t best = 0;
    for (std::int64_t i = 1; i < logits.numel(); ++i) {
        if (p[i] > best_v) {
            best_v = p[i];
            best = i;
        }
    }
    return static_cast<std::int32_t>(best);
}

std::vector<std::int32_t> generate_greedy(const ModelWeights& w, const ModelConfig& c,
                                          std::span<const std::int32_t> prompt,
                                          std::int64_t max_new, std::int32_t eos) {
    const std::int64_t ctx = static_cast<std::int64_t>(prompt.size()) + max_new;
    ModelState state = make_state(c, ctx);
    Workspace ws = make_workspace(c, kDefaultChunk, ctx);
    Tensor logits({c.vocab});
    std::vector<std::int32_t> out;
    out.reserve(static_cast<std::size_t>(max_new));
    prefill(w, c, prompt, state, ws, logits.view());
    while (static_cast<std::int64_t>(out.size()) < max_new) {
        const std::int32_t next = argmax(logits.view());
        out.push_back(next);
        if (next == eos || static_cast<std::int64_t>(out.size()) == max_new) {
            break;
        }
        const std::int32_t one[] = {next};
        forward(w, c, one, state, ws, logits.view());  // decode: one token, state carries over
    }
    return out;
}

}  // namespace bibbity
