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

}  // namespace bibbity::layers
