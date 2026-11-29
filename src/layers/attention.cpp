#include <cmath>
#include <cstring>
#include <limits>

#include "layers/layers.h"
#include "ops/ops.h"
#include "runtime/check.h"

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
                       std::span<const std::int64_t> positions, KVCache& cache, TensorView out) {
    const std::int64_t T = x.shape(0);
    const std::int64_t H = c.n_heads;      // 8 query heads
    const std::int64_t KV = c.n_kv_heads;  // 2 key/value heads
    const std::int64_t D = c.head_dim;     // 256
    const std::int64_t group = H / KV;     // 4 query heads share each KV head
    const std::int64_t P = cache.len;      // positions already cached
    BIBBITY_CHECK(static_cast<std::int64_t>(positions.size()) == T,
                  "attention: one position per token");
    BIBBITY_CHECK(P + T <= cache.capacity(), "attention: KV cache full (raise max context)");

    // 1. Projections. q_proj gives, per head, D values of q followed by D values of the
    //    output gate: [T, H, 2D]. Not [all q | all gate] (a half/half split of 4096 would be
    //    wrong).
    Tensor qg({T, H * 2 * D});
    ops::matmul(x, w.q_proj.view(), qg.view());
    Tensor q({T, H, D});
    Tensor gate({T, H * D});
    for (std::int64_t t = 0; t < T; ++t) {
        for (std::int64_t h = 0; h < H; ++h) {
            const float* src = qg.data() + (t * H + h) * 2 * D;
            std::memcpy(q.data() + (t * H + h) * D, src,
                        static_cast<std::size_t>(D) * sizeof(float));
            std::memcpy(gate.data() + (t * H + h) * D, src + D,
                        static_cast<std::size_t>(D) * sizeof(float));
        }
    }

    // 2. k and v of the new tokens go straight into the cache rows P..P+T-1.
    //    Cache rows are [KV, D] per position, so T new rows form a contiguous [T, KV*D] block.
    const TensorView k_new(cache.k.data() + P * KV * D, 2, {T, KV * D, 0, 0}, {KV * D, 1, 0, 0});
    const TensorView v_new(cache.v.data() + P * KV * D, 2, {T, KV * D, 0, 0}, {KV * D, 1, 0, 0});
    ops::matmul(x, w.k_proj.view(), k_new);
    ops::matmul(x, w.v_proj.view(), v_new);
    const TensorView k3(k_new.data(), 3, {T, KV, D, 0}, {KV * D, D, 1, 0});

    // 3. Per-head (1+w) RMSNorm on q and k (row op over head_dim), then partial RoPE.
    ops::rmsnorm_1p(q.view(), w.q_norm.view(), c.rms_eps, q.view());
    ops::rmsnorm_1p(k3, w.k_norm.view(), c.rms_eps, k3);
    ops::rope(q.view(), positions, c.rotary_dim, c.rope_theta);
    ops::rope(k3, positions, c.rotary_dim, c.rope_theta);
    cache.len = P + T;

    // 4. Causal attention, one query head at a time, so only one [T, P+T] score matrix is
    //    alive. New token t (absolute position P+t) sees cached positions 0..P+t.
    const std::int64_t S = P + T;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    Tensor scores({T, S});
    Tensor o = Tensor::zeros({T, H * D});
    const float* K = cache.k.data();
    const float* V = cache.v.data();
    for (std::int64_t h = 0; h < H; ++h) {
        const std::int64_t kvh = h / group;
        for (std::int64_t t = 0; t < T; ++t) {
            const float* qt = q.data() + (t * H + h) * D;
            float* row = scores.data() + t * S;
            for (std::int64_t s = 0; s < S; ++s) {
                // exp(-inf) = 0 in the softmax: masked positions get exactly zero weight,
                // and the diagonal keeps every row finite.
                row[s] = s <= P + t ? dot(qt, K + (s * KV + kvh) * D, D) * scale : kNegInf;
            }
        }
        ops::softmax(scores.view(), scores.view());
        for (std::int64_t t = 0; t < T; ++t) {
            const float* p = scores.data() + t * S;
            float* ot = o.data() + t * H * D + h * D;
            for (std::int64_t s = 0; s <= P + t; ++s) {
                const float* vs = V + (s * KV + kvh) * D;
                for (std::int64_t d = 0; d < D; ++d) {
                    ot[d] += p[s] * vs[d];
                }
            }
        }
    }

    // 5. Output gate, then o_proj.
    ops::sigmoid(gate.view(), gate.view());
    ops::mul(o.view(), gate.view(), o.view());
    ops::matmul(o.view(), w.o_proj.view(), out);
}

void attention_prefill(const AttentionWeights& w, const ModelConfig& c, ConstTensorView x,
                       std::span<const std::int64_t> positions, TensorView out) {
    KVCache cache;
    cache.k = Tensor({x.shape(0), c.n_kv_heads, c.head_dim});
    cache.v = Tensor({x.shape(0), c.n_kv_heads, c.head_dim});
    attention_forward(w, c, x, positions, cache, out);
}

}  // namespace bibbity::layers
