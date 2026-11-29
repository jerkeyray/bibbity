#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include "layers/layers.h"
#include "ops/ops.h"
#include "runtime/check.h"
#include "runtime/trace.h"

namespace bibbity::layers {

namespace {

float dot(const float* a, const float* b, std::int64_t n) {
    float s = 0.0f;
    for (std::int64_t i = 0; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

}  // namespace

void attention_forward(const AttentionWeights& w, const ModelConfig& c, ConstTensorView x,
                       std::span<const std::int64_t> positions, KVCache& cache, TensorView out,
                       Arena& arena) {
    const std::int64_t T = x.shape(0);
    const std::int64_t hidden = x.shape(1);
    const std::int64_t H = c.n_heads;      // 8 query heads
    const std::int64_t KV = c.n_kv_heads;  // 2 key/value heads
    const std::int64_t D = c.head_dim;     // 256
    const std::int64_t group = H / KV;     // 4 query heads share each KV head
    const std::int64_t P = cache.len;      // positions already cached
    BIBBITY_CHECK(static_cast<std::int64_t>(positions.size()) == T,
                  "attention: one position per token");
    BIBBITY_CHECK(P + T <= cache.capacity(), "attention: KV cache full (raise max context)");
    const Arena::Mark mark = arena.mark();

    // 1. Projections. q_proj gives, per head, D values of q followed by D values of the
    //    output gate: [T, H, 2D]. Not [all q | all gate] (a half/half split of 4096 would be
    //    wrong).
    const TensorView qg = arena.alloc({T, H * 2 * D});
    const TensorView k_new = arena.alloc({T, KV * D});
    const TensorView v_new = arena.alloc({T, KV * D});
    {
        BIBBITY_TRACE("attn.qkv_proj", (H * 2 * D + 2 * KV * D) * hidden * 4);
        ops::linear(x, w.q_proj.view(), qg);
        ops::linear(x, w.k_proj.view(), k_new);
        ops::linear(x, w.v_proj.view(), v_new);
    }
    const TensorView q = arena.alloc({T, H, D});
    const TensorView gate = arena.alloc({T, H * D});
    for (std::int64_t t = 0; t < T; ++t) {
        for (std::int64_t h = 0; h < H; ++h) {
            const float* src = qg.data() + (t * H + h) * 2 * D;
            std::memcpy(q.data() + (t * H + h) * D, src,
                        static_cast<std::size_t>(D) * sizeof(float));
            std::memcpy(gate.data() + (t * H + h) * D, src + D,
                        static_cast<std::size_t>(D) * sizeof(float));
        }
    }

    // 2. Per-head (1+w) RMSNorm on q and k (row op over head_dim), then partial RoPE.
    const TensorView k3(k_new.data(), 3, {T, KV, D, 0}, {KV * D, D, 1, 0});
    {
        BIBBITY_TRACE("attn.norm_rope", 2 * (T * H * D + T * KV * D) * 4);
        ops::rmsnorm_1p(q, w.q_norm.view(), c.rms_eps, q);
        ops::rmsnorm_1p(k3, w.k_norm.view(), c.rms_eps, k3);
        ops::rope(q, positions, c.rotary_dim, c.rope_theta);
        ops::rope(k3, positions, c.rotary_dim, c.rope_theta);
    }

    // 3. Append the new k and v to the paged cache: position P+t, KV head h goes to
    //    cache.key(P+t, h), which the block table resolves.
    for (std::int64_t t = 0; t < T; ++t) {
        for (std::int64_t h = 0; h < KV; ++h) {
            std::memcpy(cache.key(P + t, h), k_new.data() + (t * KV + h) * D,
                        static_cast<std::size_t>(D) * sizeof(float));
            std::memcpy(cache.value(P + t, h), v_new.data() + (t * KV + h) * D,
                        static_cast<std::size_t>(D) * sizeof(float));
        }
    }
    cache.len = P + T;

    // 4. Causal attention, one query head at a time, so only one [T, P+T] score matrix is
    //    alive. New token t (absolute position P+t) sees cached positions 0..P+t.
    const std::int64_t S = P + T;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    const TensorView scores = arena.alloc({T, S});
    const TensorView o = arena.alloc({T, H * D});
    std::fill_n(o.data(), o.numel(), 0.0f);
    {
        // Every cached k and v is read once per query head: 2 * S * KV * D floats, x group.
        BIBBITY_TRACE("attn.attend", 2 * S * H * D * 4);
        for (std::int64_t h = 0; h < H; ++h) {
            const std::int64_t kvh = h / group;
            for (std::int64_t t = 0; t < T; ++t) {
                const float* qt = q.data() + (t * H + h) * D;
                float* row = scores.data() + t * S;
                for (std::int64_t s = 0; s < S; ++s) {
                    // exp(-inf) = 0 in the softmax: masked positions get exactly zero weight,
                    // and the diagonal keeps every row finite.
                    row[s] = s <= P + t ? dot(qt, cache.key(s, kvh), D) * scale : kNegInf;
                }
            }
            ops::softmax(scores, scores);
            for (std::int64_t t = 0; t < T; ++t) {
                const float* p = scores.data() + t * S;
                float* ot = o.data() + t * H * D + h * D;
                for (std::int64_t s = 0; s <= P + t; ++s) {
                    const float* vs = cache.value(s, kvh);
                    for (std::int64_t d = 0; d < D; ++d) {
                        ot[d] += p[s] * vs[d];
                    }
                }
            }
        }
    }

    // 5. Output gate, then o_proj.
    {
        BIBBITY_TRACE("attn.o_proj", hidden * H * D * 4);
        ops::sigmoid(gate, gate);
        ops::mul(o, gate, o);
        ops::linear(o, w.o_proj.view(), out);
    }
    arena.release(mark);
}

}  // namespace bibbity::layers
