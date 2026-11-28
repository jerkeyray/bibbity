#include <cmath>
#include <limits>

#include "layers/layers.h"
#include "ops/ops.h"
#include "runtime/check.h"

namespace bibbity::layers {

namespace {

// A contiguous [T, a * b] buffer viewed as [T, a, b]: same memory, no copy.
TensorView as_3d(Tensor& t, std::int64_t a, std::int64_t b) {
    const std::int64_t rows = t.shape(0);
    BIBBITY_CHECK(t.numel() == rows * a * b, "as_3d: size mismatch");
    return TensorView(t.data(), 3, {rows, a, b, 0}, {a * b, b, 1, 0});
}

float dot(const float* a, const float* b, std::int64_t n) {
    float s = 0.0f;
    for (std::int64_t i = 0; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

}  // namespace

void attention_prefill(const AttentionWeights& w, const ModelConfig& c, ConstTensorView x,
                       std::span<const std::int64_t> positions, TensorView out) {
    const std::int64_t T = x.shape(0);
    const std::int64_t H = c.n_heads;      // 8 query heads
    const std::int64_t KV = c.n_kv_heads;  // 2 key/value heads
    const std::int64_t D = c.head_dim;     // 256
    const std::int64_t group = H / KV;     // 4 query heads share each KV head
    BIBBITY_CHECK(static_cast<std::int64_t>(positions.size()) == T,
                  "attention: one position per token");

    // 1. Projections. q_proj gives, per head, D values of q followed by D values of the
    //    output gate: [T, H, 2D]. Not [all q | all gate] (a half/half split of 4096 would be
    //    wrong). k and v are [T, KV, D].
    Tensor qg({T, H * 2 * D});
    ops::matmul(x, w.q_proj.view(), qg.view());
    Tensor q({T, H, D});
    Tensor gate({T, H * D});
    for (std::int64_t t = 0; t < T; ++t) {
        for (std::int64_t h = 0; h < H; ++h) {
            const float* src = qg.data() + (t * H + h) * 2 * D;
            float* qd = q.data() + (t * H + h) * D;
            float* gd = gate.data() + (t * H + h) * D;
            for (std::int64_t d = 0; d < D; ++d) {
                qd[d] = src[d];
                gd[d] = src[D + d];
            }
        }
    }
    Tensor k({T, KV * D});
    Tensor v({T, KV * D});
    ops::matmul(x, w.k_proj.view(), k.view());
    ops::matmul(x, w.v_proj.view(), v.view());
    const TensorView k3 = as_3d(k, KV, D);

    // 2. Per-head (1+w) RMSNorm on q and k (row op over head_dim), then partial RoPE.
    ops::rmsnorm_1p(q.view(), w.q_norm.view(), c.rms_eps, q.view());
    ops::rmsnorm_1p(k3, w.k_norm.view(), c.rms_eps, k3);
    ops::rope(q.view(), positions, c.rotary_dim, c.rope_theta);
    ops::rope(k3, positions, c.rotary_dim, c.rope_theta);

    // 3. Causal attention, one query head at a time, so only one [T, T] score matrix is
    //    alive (8x less memory than all heads at once: 64 MB at 4K tokens instead of 512).
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    Tensor scores({T, T});
    Tensor o = Tensor::zeros({T, H * D});
    for (std::int64_t h = 0; h < H; ++h) {
        const std::int64_t kvh = h / group;
        for (std::int64_t t = 0; t < T; ++t) {
            const float* qt = q.data() + (t * H + h) * D;
            float* row = scores.data() + t * T;
            for (std::int64_t s = 0; s < T; ++s) {
                // Token t may look at s <= t only. exp(-inf) = 0 in the softmax, so masked
                // positions get exactly zero weight (and the diagonal keeps every row finite).
                row[s] = s <= t ? dot(qt, k.data() + (s * KV + kvh) * D, D) * scale : kNegInf;
            }
        }
        ops::softmax(scores.view(), scores.view());  // over s, per t
        for (std::int64_t t = 0; t < T; ++t) {
            const float* p = scores.data() + t * T;
            float* ot = o.data() + t * H * D + h * D;
            for (std::int64_t s = 0; s <= t; ++s) {
                const float* vs = v.data() + (s * KV + kvh) * D;
                for (std::int64_t d = 0; d < D; ++d) {
                    ot[d] += p[s] * vs[d];  // weighted sum of value rows
                }
            }
        }
    }

    // 4. Output gate, then o_proj.
    ops::sigmoid(gate.view(), gate.view());
    ops::mul(o.view(), gate.view(), o.view());
    ops::matmul(o.view(), w.o_proj.view(), out);
}

}  // namespace bibbity::layers
