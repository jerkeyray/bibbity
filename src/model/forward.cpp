#include "model/forward.h"

#include <cstdio>
#include <numeric>
#include <string>

#include "layers/layers.h"
#include "ops/ops.h"
#include "runtime/check.h"

namespace bibbity {

namespace {

std::string layer_tag(std::int64_t l, const char* stage) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "layer_%02lld.%s", static_cast<long long>(l), stage);
    return buf;
}

}  // namespace

void forward(const ModelWeights& w, const ModelConfig& c, std::span<const std::int32_t> ids,
             ModelState& state, TensorView logits, const Observer& observe) {
    const auto T = static_cast<std::int64_t>(ids.size());
    BIBBITY_CHECK(T > 0, "forward: no tokens");
    BIBBITY_CHECK(logits.rank() == 1 && logits.shape(0) == c.vocab,
                  "forward: logits must be [vocab]");
    auto see = [&](std::string_view name, ConstTensorView v) {
        if (observe) observe(name, v);
    };

    std::vector<std::int64_t> positions(static_cast<std::size_t>(T));
    std::iota(positions.begin(), positions.end(), state.pos);

    Tensor h({T, c.hidden});  // the residual stream
    ops::embedding(w.embed.view(), ids, h.view());
    see("embed", h.view());

    Tensor x({T, c.hidden});  // normed input to a sublayer
    Tensor y({T, c.hidden});  // sublayer output
    for (std::int64_t l = 0; l < c.n_layers(); ++l) {
        const auto li = static_cast<std::size_t>(l);
        const LayerWeights& lw = w.layers[li];
        see(layer_tag(l, "in"), h.view());

        ops::rmsnorm_1p(h.view(), lw.input_norm.view(), c.rms_eps, x.view());
        see(layer_tag(l, "mixer_in"), x.view());
        if (lw.type == LayerType::Attention) {
            layers::attention_forward(lw.attn, c, x.view(), positions, state.kv[li], y.view());
        } else {
            layers::deltanet_forward(lw.delta, c, x.view(), state.delta[li], y.view());
        }
        see(layer_tag(l, "mixer"), y.view());
        ops::add(h.view(), y.view(), h.view());  // residual

        ops::rmsnorm_1p(h.view(), lw.post_norm.view(), c.rms_eps, x.view());
        see(layer_tag(l, "mlp_in"), x.view());
        layers::ffn(lw.mlp, x.view(), y.view());
        see(layer_tag(l, "mlp"), y.view());
        ops::add(h.view(), y.view(), h.view());  // residual
    }

    ops::rmsnorm_1p(h.view(), w.final_norm.view(), c.rms_eps, x.view());
    see("final_norm", x.view());
    // Tied output layer: logits = embed · h_last. The embedding table is [vocab, hidden],
    // already the [out, in] layout matvec wants.
    ops::matvec(w.embed.view(), x.view().row(T - 1), logits);
    state.pos += T;
}

std::int32_t argmax(ConstTensorView logits) {
    const float* p = logits.data();
    std::int64_t best = 0;
    for (std::int64_t i = 1; i < logits.numel(); ++i) {
        best = p[i] > p[best] ? i : best;
    }
    return static_cast<std::int32_t>(best);
}

std::vector<std::int32_t> generate_greedy(const ModelWeights& w, const ModelConfig& c,
                                          std::span<const std::int32_t> prompt,
                                          std::int64_t max_new, std::int32_t eos) {
    ModelState state = make_state(c, static_cast<std::int64_t>(prompt.size()) + max_new);
    Tensor logits({c.vocab});
    std::vector<std::int32_t> out;
    forward(w, c, prompt, state, logits.view());  // prefill
    while (static_cast<std::int64_t>(out.size()) < max_new) {
        const std::int32_t next = argmax(logits.view());
        out.push_back(next);
        if (next == eos || static_cast<std::int64_t>(out.size()) == max_new) {
            break;
        }
        const std::int32_t one[] = {next};
        forward(w, c, one, state, logits.view());  // decode: one token, state carries over
    }
    return out;
}

}  // namespace bibbity
