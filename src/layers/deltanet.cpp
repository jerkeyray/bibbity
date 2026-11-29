// Gated DeltaNet, recurrent form: the same math as tools/reference.py `deltanet()` and HF's
// torch_recurrent_gated_delta_rule. Handles a whole prompt or a single token: the conv and
// recurrent state carry over between calls.

#include <cmath>
#include <cstring>

#include "layers/layers.h"
#include "ops/ops.h"
#include "runtime/check.h"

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
                      DeltaNetState& state, TensorView out) {
    const std::int64_t T = x.shape(0);
    const std::int64_t C = c.lin_qkv_dim();  // 6144 = q 2048 | k 2048 | v 2048
    const std::int64_t K = c.conv_kernel;    // 4
    const std::int64_t H = c.lin_v_heads;    // 16
    const std::int64_t Dk = c.lin_k_dim;     // 128
    const std::int64_t Dv = c.lin_v_dim;     // 128

    // 1. Joint q|k|v projection, then the causal conv over [previous K-1 inputs ; this call's
    //    inputs]. The conv for output t reads inputs t-3..t, so the first outputs of this
    //    call need the last 3 inputs of the previous call: that's the conv state.
    Tensor xc({K - 1 + T, C});
    std::memcpy(xc.data(), state.conv.data(),
                static_cast<std::size_t>((K - 1) * C) * sizeof(float));
    ops::matmul(x, w.in_proj_qkv.view(), xc.view().slice(K - 1, K - 1 + T));
    Tensor conv({K - 1 + T, C});
    ops::conv1d_causal(xc.view(), w.conv.view(), conv.view());
    // The last K-1 inputs become the state for the next call.
    std::memcpy(state.conv.data(), xc.data() + T * C,
                static_cast<std::size_t>((K - 1) * C) * sizeof(float));
    // Rows 0..K-2 of `conv` saw the zero padding before the state, not real inputs: skip them.
    const TensorView qkv = conv.view().slice(K - 1, K - 1 + T);  // [T, C]
    ops::silu(qkv, qkv);

    // 2. Split into per-head q, k, v (contiguous copies: the row ops need contiguous input).
    Tensor q({T, H, Dk});
    Tensor k({T, H, Dk});
    Tensor v({T, H, Dv});
    for (std::int64_t t = 0; t < T; ++t) {
        const float* row = qkv.data() + t * C;
        std::memcpy(q.data() + t * H * Dk, row, static_cast<std::size_t>(H * Dk) * sizeof(float));
        std::memcpy(k.data() + t * H * Dk, row + H * Dk,
                    static_cast<std::size_t>(H * Dk) * sizeof(float));
        std::memcpy(v.data() + t * H * Dv, row + 2 * H * Dk,
                    static_cast<std::size_t>(H * Dv) * sizeof(float));
    }
    ops::l2norm(q.view(), kL2Eps, q.view());
    ops::l2norm(k.view(), kL2Eps, k.view());
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(Dk));
    for (std::int64_t i = 0; i < q.numel(); ++i) {
        q.data()[i] *= q_scale;
    }

    // 3. Per token and head: beta (write strength) and decay (how much of S survives).
    //    g = -exp(A_log) * softplus(a + dt_bias) < 0, so decay = exp(g) is in (0, 1).
    Tensor z({T, H * Dv});
    Tensor beta({T, H});
    Tensor decay({T, H});
    ops::matmul(x, w.in_proj_z.view(), z.view());
    ops::matmul(x, w.in_proj_b.view(), beta.view());
    ops::sigmoid(beta.view(), beta.view());
    ops::matmul(x, w.in_proj_a.view(), decay.view());
    for (std::int64_t t = 0; t < T; ++t) {
        for (std::int64_t h = 0; h < H; ++h) {
            float& d = decay.data()[t * H + h];
            const float g = -std::exp(w.a_log.data()[h]) * softplus(d + w.dt_bias.data()[h]);
            d = std::exp(g);
        }
    }

    // 4. The recurrence. S (per head, Dk x Dv, v contiguous) is a fixed-size memory:
    //      S     = S * decay                 forget a little
    //      recall = Sᵀ k                     what S currently returns for key k
    //      delta = (v - recall) * beta       the correction toward v
    //      S     = S + k ⊗ delta             write it
    //      o     = Sᵀ q                      read with q
    //    Two passes over S per token: decay + recall, then write + read.
    Tensor o = Tensor::zeros({T, H, Dv});
    Tensor recall({Dv});
    for (std::int64_t t = 0; t < T; ++t) {
        for (std::int64_t h = 0; h < H; ++h) {
            float* S = state.s.data() + h * Dk * Dv;
            const float* kt = k.data() + (t * H + h) * Dk;
            const float* qt = q.data() + (t * H + h) * Dk;
            const float* vt = v.data() + (t * H + h) * Dv;
            const float dec = decay.data()[t * H + h];
            const float bt = beta.data()[t * H + h];
            float* rc = recall.data();
            for (std::int64_t j = 0; j < Dv; ++j) {
                rc[j] = 0.0f;
            }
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

    // 5. Gated output norm per head: rmsnorm(o) * w (plain weight) * silu(z), then out_proj.
    ops::rmsnorm(o.view(), w.norm.view(), c.rms_eps, o.view());
    ops::silu(z.view(), z.view());
    const TensorView o_flat(o.data(), 2, {T, H * Dv, 0, 0}, {H * Dv, 1, 0, 0});
    ops::mul(o_flat, z.view(), o_flat);
    ops::matmul(o_flat, w.out_proj.view(), out);
}

}  // namespace bibbity::layers
