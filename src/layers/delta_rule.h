#pragma once
// One token of the gated delta rule on one head. S (per head, Dk x Dv, v contiguous) is a
// fixed-size memory:
//   S      = S * decay                 forget a little
//   recall = Sᵀ k                      what S currently returns for key k
//   delta  = (v - recall) * beta       the correction toward v
//   S      = S + k ⊗ delta             write it
//   o      = Sᵀ q                      read with q (optional)
// Two passes over S per token: decay + recall, then write + read. The layer, speculative
// rollback and lossy-checkpoint replay all call this one function, so replaying logged inputs
// reproduces the layer's state bit for bit (E2E.RecurrenceReplayIsExact).

#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace bibbity::layers {

namespace detail {

// Keep the write identical for forward and replay. Specialize the optional read so
// the state-only path has no output traffic or branch inside the loop.
template <bool Read>
inline void delta_rule_write(float* __restrict S, const float* __restrict k,
                             const float* __restrict delta, const float* __restrict q,
                             float* __restrict o, std::int64_t Dk, std::int64_t Dv) {
#pragma clang fp contract(off)
    if constexpr (Read) std::fill_n(o, Dv, 0.0f);
    const std::int64_t vector_end = Dv - Dv % 4;
    for (std::int64_t i = 0; i < Dk; ++i) {
        float* row = S + i * Dv;
        const float32x4_t ki = vdupq_n_f32(k[i]);
        float32x4_t qi;
        if constexpr (Read) qi = vdupq_n_f32(q[i]);
        for (std::int64_t j = 0; j < vector_end; j += 4) {
            const float32x4_t updated = vfmaq_f32(vld1q_f32(row + j), ki, vld1q_f32(delta + j));
            vst1q_f32(row + j, updated);
            if constexpr (Read) {
                vst1q_f32(o + j, vfmaq_f32(vld1q_f32(o + j), updated, qi));
            }
        }
        for (std::int64_t j = vector_end; j < Dv; ++j) {
            row[j] = std::fma(k[i], delta[j], row[j]);
            if constexpr (Read) o[j] = std::fma(row[j], q[i], o[j]);
        }
    }
}

}  // namespace detail

// One token on one head, shared by forward and state replay. S is row-major [Dk, Dv].
// The buffers are disjoint and rc holds Dv floats of scratch. If q and o are supplied,
// the step also writes o = Sᵀq from the updated state.
// SIMD spans v columns, so each sum still visits the k rows in order. Decay rounds
// before recall, and all multiply-adds are explicitly fused.
inline void delta_rule_step(float* __restrict S, const float* __restrict k,
                            const float* __restrict v, float decay, float beta,
                            const float* __restrict q, float* __restrict o,
                            float* __restrict rc, std::int64_t Dk, std::int64_t Dv) {
#pragma clang fp contract(off)
    const std::int64_t vector_end = Dv - Dv % 4;
    const float32x4_t decay_vec = vdupq_n_f32(decay);
    const float32x4_t beta_vec = vdupq_n_f32(beta);
    std::fill_n(rc, Dv, 0.0f);
    for (std::int64_t i = 0; i < Dk; ++i) {
        float* row = S + i * Dv;
        const float32x4_t ki = vdupq_n_f32(k[i]);
        for (std::int64_t j = 0; j < vector_end; j += 4) {
            const float32x4_t decayed = vmulq_f32(vld1q_f32(row + j), decay_vec);
            vst1q_f32(row + j, decayed);
            vst1q_f32(rc + j, vfmaq_f32(vld1q_f32(rc + j), decayed, ki));
        }
        for (std::int64_t j = vector_end; j < Dv; ++j) {
            row[j] *= decay;
            rc[j] = std::fma(row[j], k[i], rc[j]);
        }
    }
    for (std::int64_t j = 0; j < vector_end; j += 4) {
        const float32x4_t error = vsubq_f32(vld1q_f32(v + j), vld1q_f32(rc + j));
        vst1q_f32(rc + j, vmulq_f32(error, beta_vec));
    }
    for (std::int64_t j = vector_end; j < Dv; ++j) rc[j] = (v[j] - rc[j]) * beta;
    if (q != nullptr && o != nullptr) {
        detail::delta_rule_write<true>(S, k, rc, q, o, Dk, Dv);
    } else {
        detail::delta_rule_write<false>(S, k, rc, nullptr, nullptr, Dk, Dv);
    }
}

// Undo one delta_rule_step given the same (k, v, decay, beta): an approximate inverse, for
// studying rollback without a saved copy of S. Writing delta = beta (v − (γS)ᵀk) into row i
// as k_i delta makes the step linear in S (γ = decay):
//   S' = (I − β k kᵀ) γS + β k vᵀ.
// (I − β k kᵀ) is a rank-one change of I, so Sherman–Morrison gives its inverse,
// I + c k kᵀ with c = β / (1 − β kᵀk), and
//   γS = (I + c k kᵀ)(S' − β k vᵀ),   S = γS / γ.
// Two passes, like the forward step: subtract the write while summing u = (S' − β k vᵀ)ᵀk,
// then add c k uᵀ and divide by γ. An error already in S' comes back multiplied by 1/γ,
// and by 1/|γ (1 − β kᵀk)| along k, per undone token: small decay or β kᵀk near 1 loses
// accuracy (bench/micro/inverse_rollback.cpp measures how much on real text). Singular, and
// the result not finite, when γ = 0 or β kᵀk = 1. u holds Dv floats of scratch.
inline void delta_rule_undo(float* __restrict S, const float* __restrict k,
                            const float* __restrict v, float decay, float beta,
                            float* __restrict u, std::int64_t Dk, std::int64_t Dv) {
    double kk = 0;
    for (std::int64_t i = 0; i < Dk; ++i) kk += static_cast<double>(k[i]) * k[i];
    const float c = static_cast<float>(beta / (1.0 - beta * kk));
    const float inv_decay = 1.0f / decay;
    const std::int64_t vector_end = Dv - Dv % 4;
    std::fill_n(u, Dv, 0.0f);
    for (std::int64_t i = 0; i < Dk; ++i) {
        float* row = S + i * Dv;
        const float bk = -beta * k[i];
        const float32x4_t bki = vdupq_n_f32(bk);
        const float32x4_t ki = vdupq_n_f32(k[i]);
        for (std::int64_t j = 0; j < vector_end; j += 4) {
            const float32x4_t t = vfmaq_f32(vld1q_f32(row + j), bki, vld1q_f32(v + j));
            vst1q_f32(row + j, t);
            vst1q_f32(u + j, vfmaq_f32(vld1q_f32(u + j), t, ki));
        }
        for (std::int64_t j = vector_end; j < Dv; ++j) {
            row[j] = std::fma(bk, v[j], row[j]);
            u[j] = std::fma(row[j], k[i], u[j]);
        }
    }
    const float32x4_t scale = vdupq_n_f32(inv_decay);
    for (std::int64_t i = 0; i < Dk; ++i) {
        float* row = S + i * Dv;
        const float32x4_t cki = vdupq_n_f32(c * k[i]);
        for (std::int64_t j = 0; j < vector_end; j += 4) {
            const float32x4_t t = vfmaq_f32(vld1q_f32(row + j), cki, vld1q_f32(u + j));
            vst1q_f32(row + j, vmulq_f32(t, scale));
        }
        for (std::int64_t j = vector_end; j < Dv; ++j) {
            row[j] = std::fma(c * k[i], u[j], row[j]) * inv_decay;
        }
    }
}

// The same recurrence over a run of tokens, for columns [j0, j0 + 4 * W) of one head.
// Column j of S only ever meets column j of v, recall, delta and o, so column blocks are
// independent and can run on different threads. Within the block, token t's write and read
// share one sweep over S with token t + 1's decay and recall, and the per-token vectors stay
// in registers. Every value goes through the same operations in the same order as
// delta_rule_step, so for finite inputs the state and outputs are bit-identical to calling
// it token by token (NaN payload bits may differ).
//
// Token t's inputs: k + t * k_stride (Dk floats), q likewise, v + t * v_stride, decay and
// beta at t * g_stride; o + t * v_stride receives Dv floats (only this block's columns).
template <int W>
inline void delta_rule_columns(float* __restrict S, std::int64_t Dk, std::int64_t Dv,
                               std::int64_t j0, std::int64_t T, const float* __restrict k,
                               const float* __restrict q, std::int64_t k_stride,
                               const float* __restrict v, float* __restrict o,
                               std::int64_t v_stride, const float* __restrict decay,
                               const float* __restrict beta, std::int64_t g_stride) {
#pragma clang fp contract(off)
    float* const base = S + j0;
    float32x4_t rc[W];
    {
        // Token 0: decay and recall.
        const float32x4_t d = vdupq_n_f32(decay[0]);
        for (int c = 0; c < W; ++c) rc[c] = vdupq_n_f32(0.0f);
        for (std::int64_t i = 0; i < Dk; ++i) {
            float* row = base + i * Dv;
            const float32x4_t ki = vdupq_n_f32(k[i]);
            for (int c = 0; c < W; ++c) {
                const float32x4_t decayed = vmulq_f32(vld1q_f32(row + 4 * c), d);
                vst1q_f32(row + 4 * c, decayed);
                rc[c] = vfmaq_f32(rc[c], decayed, ki);
            }
        }
    }
    for (std::int64_t t = 0; t < T; ++t) {
        const float* vt = v + t * v_stride + j0;
        const float32x4_t b = vdupq_n_f32(beta[t * g_stride]);
        float32x4_t delta[W], out[W];
        for (int c = 0; c < W; ++c) {
            delta[c] = vmulq_f32(vsubq_f32(vld1q_f32(vt + 4 * c), rc[c]), b);
            out[c] = vdupq_n_f32(0.0f);
            rc[c] = vdupq_n_f32(0.0f);
        }
        const float* kt = k + t * k_stride;
        const float* qt = q + t * k_stride;
        if (t + 1 < T) {
            // Write and read for token t, then decay and recall for token t + 1.
            const float* kn = kt + k_stride;
            const float32x4_t d = vdupq_n_f32(decay[(t + 1) * g_stride]);
            for (std::int64_t i = 0; i < Dk; ++i) {
                float* row = base + i * Dv;
                const float32x4_t ki = vdupq_n_f32(kt[i]);
                const float32x4_t qi = vdupq_n_f32(qt[i]);
                const float32x4_t kni = vdupq_n_f32(kn[i]);
                for (int c = 0; c < W; ++c) {
                    const float32x4_t updated = vfmaq_f32(vld1q_f32(row + 4 * c), ki, delta[c]);
                    out[c] = vfmaq_f32(out[c], updated, qi);
                    const float32x4_t decayed = vmulq_f32(updated, d);
                    vst1q_f32(row + 4 * c, decayed);
                    rc[c] = vfmaq_f32(rc[c], decayed, kni);
                }
            }
        } else {
            for (std::int64_t i = 0; i < Dk; ++i) {
                float* row = base + i * Dv;
                const float32x4_t ki = vdupq_n_f32(kt[i]);
                const float32x4_t qi = vdupq_n_f32(qt[i]);
                for (int c = 0; c < W; ++c) {
                    const float32x4_t updated = vfmaq_f32(vld1q_f32(row + 4 * c), ki, delta[c]);
                    vst1q_f32(row + 4 * c, updated);
                    out[c] = vfmaq_f32(out[c], updated, qi);
                }
            }
        }
        float* ot = o + t * v_stride + j0;
        for (int c = 0; c < W; ++c) vst1q_f32(ot + 4 * c, out[c]);
    }
}

}  // namespace bibbity::layers
