// Gated DeltaNet, recurrent form: the same math as tools/reference.py `deltanet()` and HF's
// torch_recurrent_gated_delta_rule. Handles a prompt chunk or a single token: the conv and
// recurrent state carry over between calls.

#include <algorithm>
#include <cmath>
#include <cstring>

#include "layers/delta_rule.h"
#include "layers/layers.h"
#include "ops/ops.h"
#include "runtime/trace.h"
#include "sched/thread_pool.h"

namespace bibbity::layers {

namespace {

// log(1 + e^x) without overflow: max(x, 0) + log1p(e^-|x|).
float softplus(float x) {
    return std::fmax(x, 0.0f) + std::log1p(std::exp(-std::fabs(x)));
}

// HF's l2norm uses this eps, hardcoded (not config.rms_norm_eps, though both are 1e-6).
constexpr float kL2Eps = 1e-6f;

// Columns of a head's state per recurrence task (four NEON registers per row).
constexpr std::int64_t kColumnBlock = 16;
// Calls with at most this many tokens keep one task per head.
constexpr std::int64_t kColumnMinTokens = 8;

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
    const TensorView qkv = arena.alloc({T, C});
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
        ops::conv1d_causal_tail(xc, w.conv.view(), qkv);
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

    // 3. The recurrence. Columns of each head's state are independent, so tasks own a
    //    block of columns of one head and walk every token in order. Logging the inputs
    //    for replay is done once per head, by its first block.
    const TensorView o = arena.alloc({T, H, Dv});
    const std::int64_t log_slots = state.log.empty() ? 0 : state.log.shape(0);
    {
        // Decode and verification (a few tokens), shapes that don't split into whole blocks
        // and shapes with more blocks than the pool can index run one task per head with the
        // token-at-a-time step: for one token, 128 small tasks cost more than they save.
        constexpr std::int64_t kMaxTasks = 65535;
        const bool columns = T > kColumnMinTokens && Dv % kColumnBlock == 0 &&
                             H * (Dv / kColumnBlock) <= kMaxTasks;
        const std::int64_t blocks = columns ? Dv / kColumnBlock : 1;
        // S (16 heads x 128 x 128 x 4 B = 1 MiB here) is read and written once per sweep:
        // T + 1 sweeps on the fused path, two per token on the step path.
        const std::int64_t sweeps = columns ? T + 1 : 2 * T;
        BIBBITY_TRACE("dnet.recurrence", 2 * sweeps * H * Dk * Dv * 4);
        const TensorView recall = columns ? TensorView() : arena.alloc({H, Dv});
        auto run_block = [&](int task) {
            const std::int64_t h = task / blocks;
            const std::int64_t j0 = (task % blocks) * kColumnBlock;
            if (log_slots > 0 && j0 == 0) {
                for (std::int64_t t = 0; t < T; ++t) {
                    // Record this token's inputs for replay: (k, v, decay, beta).
                    const std::int64_t th = t * H + h;
                    const std::int64_t slot = (state.logged + t) % log_slots;
                    float* e = state.log.data() + (slot * H + h) * (Dk + Dv + 2);
                    std::copy_n(k.data() + th * Dk, Dk, e);
                    std::copy_n(v.data() + th * Dv, Dv, e + Dk);
                    e[Dk + Dv] = decay.data()[th];
                    e[Dk + Dv + 1] = beta.data()[th];
                }
            }
            if (!columns) {
                float* S = state.s.data() + h * Dk * Dv;
                for (std::int64_t t = 0; t < T; ++t) {
                    const std::int64_t th = t * H + h;
                    delta_rule_step(S, k.data() + th * Dk, v.data() + th * Dv,
                                    decay.data()[th], beta.data()[th], q.data() + th * Dk,
                                    o.data() + th * Dv, recall.data() + h * Dv, Dk, Dv);
                }
                return;
            }
            delta_rule_columns<kColumnBlock / 4>(
                state.s.data() + h * Dk * Dv, Dk, Dv, j0, T, k.data() + h * Dk,
                q.data() + h * Dk, H * Dk, v.data() + h * Dv, o.data() + h * Dv, H * Dv,
                decay.data() + h, beta.data() + h, H);
        };
        sched::pool().run(static_cast<int>(H * blocks), run_block, {"deltanet", H, Dv});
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
