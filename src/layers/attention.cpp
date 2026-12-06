#include <algorithm>
#include <cmath>
#include <cstring>

#include "layers/layers.h"
#include "ops/ops.h"
#include "runtime/check.h"
#include "runtime/trace.h"

namespace bibbity::layers {

void attention_forward(const AttentionWeights& w, const ModelConfig& c, ConstTensorView x,
                       std::span<const std::int64_t> positions, KVCache& cache, TensorView out,
                       Arena& arena) {
    const std::int64_t T = x.shape(0);
    const std::int64_t H = c.n_heads;      // 8 query heads
    const std::int64_t KV = c.n_kv_heads;  // 2 key/value heads
    const std::int64_t D = c.head_dim;     // 256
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
        BIBBITY_TRACE("attn.qkv_proj", w.q_proj.bytes() + w.k_proj.bytes() + w.v_proj.bytes());
        ops::linear(x, w.q_proj, qg);
        ops::linear(x, w.k_proj, k_new);
        ops::linear(x, w.v_proj, v_new);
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

    // 4. Causal attention: token t (absolute position P+t) sees cached positions 0..P+t.
    //    Blocked online softmax, each key/value row read once per KV-head group (attend.cpp).
    const TensorView o = arena.alloc({T, H * D});
    {
        // Each new token reads every cached k and v row once per KV head.
        BIBBITY_TRACE("attn.attend", 2 * T * (P + T) * KV * D * 4);
        attend(q, cache, P, o, arena);
    }

    // 5. Output gate, then o_proj.
    {
        BIBBITY_TRACE("attn.o_proj", w.o_proj.bytes());
        ops::sigmoid(gate, gate);
        ops::mul(o, gate, o);
        ops::linear(o, w.o_proj, out);
    }
    arena.release(mark);
}

}  // namespace bibbity::layers
