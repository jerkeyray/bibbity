#include "model/mtp.h"

#include <algorithm>
#include <cstring>

#include "layers/layers.h"
#include "ops/ops.h"
#include "research/int4.h"
#include "runtime/check.h"
#include "runtime/trace.h"

namespace bibbity {

namespace {

void mtp_chunk(const ModelWeights& w, const ModelConfig& c, ConstTensorView hidden,
               std::span<const std::int32_t> next, KVCache& cache, Workspace& ws,
               TensorView out) {
    const MtpWeights& m = *w.mtp;
    const auto T = static_cast<std::int64_t>(next.size());
    const std::int64_t H = c.hidden;
    Arena& arena = ws.arena;
    const Arena::Mark mark = arena.mark();
    const std::span<const std::int64_t> positions(ws.positions.data(), static_cast<std::size_t>(T));
    for (std::int64_t t = 0; t < T; ++t) {
        ws.positions[static_cast<std::size_t>(t)] = cache.len + t;  // the hidden's position
    }

    // 1. The input: fc([rmsnorm(embedding) | rmsnorm(hidden)]). Order matters: hidden first
    //    still runs, but almost never predicts the right token.
    const TensorView x = arena.alloc({T, H});  // the block's residual stream
    {
        BIBBITY_TRACE("mtp.fc", m.fc.bytes());
        const Arena::Mark in_mark = arena.mark();
        const TensorView e = arena.alloc({T, H});
        const TensorView hn = arena.alloc({T, H});
        const TensorView cat = arena.alloc({T, 2 * H});
        ops::embedding(w.embed, next, e);
        ops::rmsnorm_1p(e, m.norm_embed.view(), c.rms_eps, e);
        ops::rmsnorm_1p(hidden, m.norm_hidden.view(), c.rms_eps, hn);
        for (std::int64_t t = 0; t < T; ++t) {
            std::memcpy(cat.data() + t * 2 * H, e.data() + t * H,
                        static_cast<std::size_t>(H) * sizeof(float));
            std::memcpy(cat.data() + t * 2 * H + H, hn.data() + t * H,
                        static_cast<std::size_t>(H) * sizeof(float));
        }
        ops::linear(cat, m.fc, x);
        arena.release(in_mark);
    }

    // 2. One decoder layer, as in the main model: norm, gated attention, residual, norm,
    //    FFN, residual. Then the block's own final norm.
    const TensorView a = arena.alloc({T, H});
    const TensorView y = arena.alloc({T, H});
    const LayerWeights& lw = m.layer;
    ops::rmsnorm_1p(x, lw.input_norm.view(), c.rms_eps, a);
    layers::attention_forward(lw.attn, c, a, positions, cache, y, arena);
    ops::add(x, y, x);
    ops::rmsnorm_1p(x, lw.post_norm.view(), c.rms_eps, a);
    layers::ffn(lw.mlp, a, y, arena);
    ops::add(x, y, x);
    ops::rmsnorm_1p(x, m.final_norm.view(), c.rms_eps, out);
    arena.release(mark);
}

}  // namespace

void mtp_forward(const ModelWeights& w, const ModelConfig& c, ConstTensorView hidden,
                 std::span<const std::int32_t> next, KVCache& cache, Workspace& ws,
                 TensorView out) {
    const auto T = static_cast<std::int64_t>(next.size());
    BIBBITY_CHECK(w.mtp.has_value(), "mtp_forward: the checkpoint has no MTP block");
    BIBBITY_CHECK(T > 0, "mtp_forward: no rows");
    BIBBITY_CHECK(hidden.rank() == 2 && hidden.shape(0) == T && hidden.shape(1) == c.hidden,
                  "mtp_forward: hidden must be [T, hidden]");
    BIBBITY_CHECK(out.rank() == 2 && out.shape(0) == T && out.shape(1) == c.hidden,
                  "mtp_forward: out must be [T, hidden]");
    for (std::int64_t start = 0; start < T; start += ws.max_chunk) {
        const std::int64_t n = std::min(ws.max_chunk, T - start);
        mtp_chunk(w, c, hidden.slice(start, start + n),
                  next.subspan(static_cast<std::size_t>(start), static_cast<std::size_t>(n)),
                  cache, ws, out.slice(start, start + n));
    }
}

std::int32_t mtp_draft_token(const ModelWeights& w, ConstTensorView y, std::int64_t vocab_n,
                             std::int32_t extra, TensorView scratch) {
    const std::int64_t V = w.embed.rows();
    const std::int64_t H = w.embed.cols();
    BIBBITY_CHECK(vocab_n >= 1 && vocab_n <= V, "mtp_draft_token: vocab_n out of range");
    BIBBITY_CHECK(extra < 0 || (extra >= vocab_n && extra < V),
                  "mtp_draft_token: extra must be outside [0, vocab_n)");
    BIBBITY_CHECK(scratch.rank() == 1 && scratch.shape(0) > vocab_n,
                  "mtp_draft_token: scratch needs vocab_n + 1 floats");
    // logits[0, vocab_n), then the extra id's logit at index vocab_n.
    const auto rows = [&](std::int64_t first, std::int64_t n, TensorView out) {
        if (w.embed.format() == WeightFormat::W4A8) {
            BIBBITY_CHECK(y.numel() == H && y.is_contiguous() && out.is_contiguous(),
                          "bad MTP projection shape");
            w.embed.packed().project(y.data(), out.data(), 1, first, n);
        } else if (w.embed.format() == WeightFormat::BF16) {
            ops::matvec_bf16({w.embed.bf16().data + first * H, n, H}, y, out);
        } else {
            ops::matvec_fast(w.embed.f32().slice(first, first + n), y, out);
        }
    };
    rows(0, vocab_n, scratch.slice(0, vocab_n));
    auto best = static_cast<std::int32_t>(argmax(scratch.slice(0, vocab_n)));
    if (extra >= 0) {
        rows(extra, 1, scratch.slice(vocab_n, vocab_n + 1));
        // Strictly greater: on a tie the full argmax would pick the lower id too.
        if (scratch.data()[vocab_n] > scratch.data()[best]) best = extra;
    }
    return best;
}

}  // namespace bibbity
