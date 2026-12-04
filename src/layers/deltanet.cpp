// Gated DeltaNet, recurrent form: the same math as tools/reference.py `deltanet()` and HF's
// torch_recurrent_gated_delta_rule. Handles a prompt chunk or a single token: the conv and
// recurrent state carry over between calls.

#include <algorithm>
#include <cmath>
#include <cstring>

#include "layers/layers.h"
#include "ops/ops.h"
#include "runtime/check.h"
#include "runtime/trace.h"

namespace bibbity::layers {

namespace {

// log(1 + e^x) without overflow: max(x, 0) + log1p(e^-|x|).
float softplus(float x) {
    return std::fmax(x, 0.0f) + std::log1p(std::exp(-std::fabs(x)));
}

// HF's l2norm uses this eps, hardcoded (not config.rms_norm_eps, though both are 1e-6).
constexpr float kL2Eps = 1e-6f;

}  // namespace

void deltanet_forward(const DeltaNetWeights& w, const ModelConfig& c, ConstTensorView x,
                      DeltaNetState& state, TensorView out, Arena& arena) {
    const std::int64_t T = x.shape(0);
    const std::int64_t C = c.lin_qkv_dim();  // 6144 = q 2048 | k 2048 | v 2048
    const std::int64_t K = c.conv_kernel;    // 4
    const std::int64_t H = c.lin_v_heads;    // 16
    const std::int64_t Dk = c.lin_k_dim;     // 128
    const std::int64_t Dv = c.lin_v_dim;     // 128
    const Arena::Mark mark = arena.mark();

    // 1. Joint q|k|v projection, then the causal conv over [previous K-1 inputs ; this call's
    //    inputs]. The conv for output t reads inputs t-3..t, so the first outputs of this
    //    call need the last 3 inputs of the previous call: that's the conv state.
    const TensorView xc = arena.alloc({K - 1 + T, C});
    const TensorView conv = arena.alloc({K - 1 + T, C});
    const TensorView z = arena.alloc({T, H * Dv});
    const TensorView beta = arena.alloc({T, H});
    const TensorView decay = arena.alloc({T, H});
    {
        // The four input projections all read x: qkv, z (output gate), b (beta), a (decay).
        BIBBITY_TRACE("dnet.in_proj", w.in_proj_qkv.bytes() + w.in_proj_z.bytes() +
                                           w.in_proj_a.bytes() + w.in_proj_b.bytes());
        std::memcpy(xc.data(), state.conv.data(),
                    static_cast<std::size_t>((K - 1) * C) * sizeof(float));
        ops::linear(x, w.in_proj_qkv, xc.slice(K - 1, K - 1 + T));
        ops::linear(x, w.in_proj_z, z);
        ops::linear(x, w.in_proj_b, beta);
        ops::linear(x, w.in_proj_a, decay);
    }
    {
        BIBBITY_TRACE("dnet.conv", (2 * (K - 1 + T) * C + C * K) * 4);
        ops::conv1d_causal(xc, w.conv.view(), conv);
        if (!state.conv_log.empty()) {
            // Record each new token's pre-conv input, so the conv state can be rebuilt at
            // any logged position.
            const std::int64_t R = state.conv_log.shape(0);
            for (std::int64_t t = 0; t < T; ++t) {
                std::copy_n(xc.data() + (K - 1 + t) * C, C,
                            state.conv_log.data() + ((state.logged + t) % R) * C);
            }
        }
        // The last K-1 inputs become the state for the next call.
        std::memcpy(state.conv.data(), xc.data() + T * C,
                    static_cast<std::size_t>((K - 1) * C) * sizeof(float));
    }
    // Rows 0..K-2 of `conv` saw the zero padding before the state, not real inputs: skip them.
    const TensorView qkv = conv.slice(K - 1, K - 1 + T);  // [T, C]

    // 2. silu, split into per-head q, k, v (contiguous copies: the row ops need contiguous
    //    input), l2norm q and k, scale q.
    const TensorView q = arena.alloc({T, H, Dk});
    const TensorView k = arena.alloc({T, H, Dk});
    const TensorView v = arena.alloc({T, H, Dv});
    {
        BIBBITY_TRACE("dnet.qk_norm", 3 * T * C * 4);
        ops::silu(qkv, qkv);
        for (std::int64_t t = 0; t < T; ++t) {
            const float* row = qkv.data() + t * C;
            std::memcpy(q.data() + t * H * Dk, row,
                        static_cast<std::size_t>(H * Dk) * sizeof(float));
            std::memcpy(k.data() + t * H * Dk, row + H * Dk,
                        static_cast<std::size_t>(H * Dk) * sizeof(float));
            std::memcpy(v.data() + t * H * Dv, row + 2 * H * Dk,
                        static_cast<std::size_t>(H * Dv) * sizeof(float));
        }
        ops::l2norm(q, kL2Eps, q);
        ops::l2norm(k, kL2Eps, k);
        const float q_scale = 1.0f / std::sqrt(static_cast<float>(Dk));
        for (std::int64_t i = 0; i < q.numel(); ++i) {
            q.data()[i] *= q_scale;
        }
        // beta = sigmoid(b): write strength. decay = exp(g), g = -exp(A_log) * softplus(a +
        // dt_bias) < 0.
        ops::sigmoid(beta, beta);
        for (std::int64_t t = 0; t < T; ++t) {
            for (std::int64_t h = 0; h < H; ++h) {
                float& d = decay.data()[t * H + h];
                const float g = -std::exp(w.a_log.data()[h]) * softplus(d + w.dt_bias.data()[h]);
                d = std::exp(g);
            }
        }
    }

    // 3. The recurrence. S (per head, Dk x Dv, v contiguous) is a fixed-size memory:
    //      S      = S * decay                 forget a little
    //      recall = Sᵀ k                      what S currently returns for key k
    //      delta  = (v - recall) * beta       the correction toward v
    //      S      = S + k ⊗ delta             write it
    //      o      = Sᵀ q                      read with q
    //    Two passes over S per token: decay + recall, then write + read.
    const TensorView o = arena.alloc({T, H, Dv});
    const TensorView recall = arena.alloc({Dv});
    std::fill_n(o.data(), o.numel(), 0.0f);
    {
        // Each token reads and writes all of S twice: 16 heads x 128 x 128 x 4 B = 1 MiB, x 4.
        BIBBITY_TRACE("dnet.recurrence", 4 * T * H * Dk * Dv * 4);
        for (std::int64_t t = 0; t < T; ++t) {
            for (std::int64_t h = 0; h < H; ++h) {
                float* S = state.s.data() + h * Dk * Dv;
                const float* kt = k.data() + (t * H + h) * Dk;
                const float* qt = q.data() + (t * H + h) * Dk;
                const float* vt = v.data() + (t * H + h) * Dv;
                const float dec = decay.data()[t * H + h];
                const float bt = beta.data()[t * H + h];
                if (!state.log.empty()) {
                    // Record this token's inputs for replay: (k, v, decay, beta).
                    const std::int64_t slot = (state.logged + t) % state.log.shape(0);
                    float* e = state.log.data() + (slot * H + h) * (Dk + Dv + 2);
                    std::copy_n(kt, Dk, e);
                    std::copy_n(vt, Dv, e + Dk);
                    e[Dk + Dv] = dec;
                    e[Dk + Dv + 1] = bt;
                }
                float* rc = recall.data();
                std::fill_n(rc, Dv, 0.0f);
                for (std::int64_t i = 0; i < Dk; ++i) {
                    float* row = S + i * Dv;
                    for (std::int64_t j = 0; j < Dv; ++j) {
                        row[j] *= dec;
                        rc[j] += row[j] * kt[i];
                    }
                }
                for (std::int64_t j = 0; j < Dv; ++j) {
                    rc[j] = (vt[j] - rc[j]) * bt;  // now delta
                }
                float* ot = o.data() + (t * H + h) * Dv;
                for (std::int64_t i = 0; i < Dk; ++i) {
                    float* row = S + i * Dv;
                    for (std::int64_t j = 0; j < Dv; ++j) {
                        row[j] += kt[i] * rc[j];
                        ot[j] += row[j] * qt[i];
                    }
                }
            }
        }
        state.logged += T;
    }

    // 4. Gated output norm per head: rmsnorm(o) * w (plain weight) * silu(z), then out_proj.
    {
        BIBBITY_TRACE("dnet.out_proj", w.out_proj.bytes());
        ops::rmsnorm(o, w.norm.view(), c.rms_eps, o);
        ops::silu(z, z);
        const TensorView o_flat(o.data(), 2, {T, H * Dv, 0, 0}, {H * Dv, 1, 0, 0});
        ops::mul(o_flat, z, o_flat);
        ops::linear(o_flat, w.out_proj, out);
    }
    arena.release(mark);
}

}  // namespace bibbity::layers
