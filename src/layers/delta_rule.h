#pragma once
// One token of the gated delta rule on one head's state, outside the layer. The same
// arithmetic in the same order as layers/deltanet.cpp's recurrence, so replaying logged
// inputs through it reproduces the layer's state bit for bit (E2E.RecurrenceReplayIsExact).
//
//   S = S * decay;  recall = Sᵀ k;  delta = (v - recall) * beta;  S = S + k ⊗ delta
//
// S [Dk, Dv] row-major; rc is Dv floats of scratch.

#include <algorithm>
#include <cstdint>

namespace bibbity::layers {

inline void delta_rule_update(float* S, const float* k, const float* v, float decay, float beta,
                              float* rc, std::int64_t Dk, std::int64_t Dv) {
    std::fill_n(rc, Dv, 0.0f);
    for (std::int64_t i = 0; i < Dk; ++i) {
        float* row = S + i * Dv;
        for (std::int64_t j = 0; j < Dv; ++j) {
            row[j] *= decay;
            rc[j] += row[j] * k[i];
        }
    }
    for (std::int64_t j = 0; j < Dv; ++j) rc[j] = (v[j] - rc[j]) * beta;
    for (std::int64_t i = 0; i < Dk; ++i) {
        float* row = S + i * Dv;
        for (std::int64_t j = 0; j < Dv; ++j) row[j] += k[i] * rc[j];
    }
}

}  // namespace bibbity::layers
