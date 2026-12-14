#include <arm_neon.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

#include "ops/check_shapes.h"
#include "ops/ops.h"
#include "research/int4.h"

namespace bibbity::ops {

void embedding(ConstTensorView table, std::span<const std::int32_t> ids, TensorView out) {
    BIBBITY_CHECK(table.rank() == 2 && out.rank() == 2, "embedding: table [V, H], out [T, H]");
    BIBBITY_CHECK(table.is_contiguous() && out.is_contiguous(), "embedding needs contiguous views");
    const std::int64_t vocab = table.shape(0);
    const std::int64_t hidden = table.shape(1);
    BIBBITY_CHECK(out.shape(0) == static_cast<std::int64_t>(ids.size()),
                  "embedding: out needs one row per id");
    BIBBITY_CHECK(out.shape(1) == hidden, "embedding: out row length must equal table's");

    for (std::size_t t = 0; t < ids.size(); ++t) {
        const std::int64_t id = ids[t];
        // An id from a bad tokenizer or file would read outside the table: always check.
        BIBBITY_CHECK(id >= 0 && id < vocab, "embedding: token id out of range");
        const float* src = table.data() + id * hidden;
        float* dst = out.data() + static_cast<std::int64_t>(t) * hidden;
        for (std::int64_t h = 0; h < hidden; ++h) {
            dst[h] = src[h];
        }
    }
}

void embedding(const Weight& table, std::span<const std::int32_t> ids, TensorView out) {
    if (table.format() == WeightFormat::F32) {
        embedding(table.f32(), ids, out);
        return;
    }

    BIBBITY_CHECK(out.rank() == 2 && out.is_contiguous(), "embedding: out [T, H], contiguous");
    BIBBITY_CHECK(out.shape(0) == static_cast<std::int64_t>(ids.size()),
                  "embedding: out needs one row per id");
    BIBBITY_CHECK(out.shape(1) == table.cols(), "embedding: out row length must equal table's");
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const std::int64_t id = ids[i];
        BIBBITY_CHECK(id >= 0 && id < table.rows(), "embedding: token id out of range");
        float* dst = out.data() + static_cast<std::int64_t>(i) * table.cols();
        if (table.format() == WeightFormat::W4A8) {
            table.packed().unpack_row(id, dst);
            continue;
        }
        const auto t = table.bf16();
        const std::uint16_t* src = t.data + id * t.cols;
        for (std::int64_t h = 0; h < t.cols; ++h) dst[h] = bf16_to_float(src[h]);
    }
}

void rope(TensorView x, std::span<const std::int64_t> positions, std::int64_t rotary_dim,
          double theta) {
    BIBBITY_CHECK(x.rank() == 3 && x.is_contiguous(),
                  "rope: x must be contiguous [T, heads, head_dim]");
    const std::int64_t seq = x.shape(0);
    const std::int64_t heads = x.shape(1);
    const std::int64_t head_dim = x.shape(2);
    BIBBITY_CHECK(static_cast<std::int64_t>(positions.size()) == seq,
                  "rope: one position per token");
    BIBBITY_CHECK(rotary_dim > 0 && rotary_dim % 2 == 0 && rotary_dim <= head_dim,
                  "rope: rotary_dim must be even and in (0, head_dim]");
    const std::int64_t half = rotary_dim / 2;

    for (std::int64_t t = 0; t < seq; ++t) {
        const auto pos = static_cast<double>(positions[static_cast<std::size_t>(t)]);
        for (std::int64_t i = 0; i < half; ++i) {
            // Angle in double: theta = 1e7 makes high pairs turn very slowly, and at large
            // positions a float32 angle would lose digits before sin/cos even run. HF does
            // this in float32; the golden tests agree to fp32 noise either way.
            const double inv_freq =
                std::pow(theta, -2.0 * static_cast<double>(i) / static_cast<double>(rotary_dim));
            const double angle = pos * inv_freq;
            const auto c = static_cast<float>(std::cos(angle));
            const auto s = static_cast<float>(std::sin(angle));
            // Same angle for every head at this token, so compute it once and loop heads.
            for (std::int64_t h = 0; h < heads; ++h) {
                float* v = x.data() + (t * heads + h) * head_dim;
                const float x1 = v[i];
                const float x2 = v[i + half];
                // Rotate the 2-D point (x1, x2) by `angle`. With rotate_half([x1, x2]) =
                // [-x2, x1], HF's x*cos + rotate_half(x)*sin is exactly this.
                v[i] = x1 * c - x2 * s;
                v[i + half] = x2 * c + x1 * s;
            }
        }
        // dims rotary_dim..head_dim: untouched (partial RoPE)
    }
}

void conv1d_causal(ConstTensorView x, ConstTensorView w, TensorView out) {
    BIBBITY_CHECK(x.rank() == 2 && w.rank() == 2 && out.rank() == 2,
                  "conv1d: x [T, C], w [C, K], out [T, C]");
    BIBBITY_CHECK(x.is_contiguous() && w.is_contiguous() && out.is_contiguous(),
                  "conv1d needs contiguous views");
    const std::int64_t seq = x.shape(0);
    const std::int64_t channels = x.shape(1);
    const std::int64_t kernel = w.shape(1);
    BIBBITY_CHECK(w.shape(0) == channels, "conv1d: w needs one filter per channel");
    BIBBITY_CHECK(detail::same_shape(x, out), "conv1d: out shape must match x");
    // Output t reads inputs up to K-1 steps back: writing out[t] into x would corrupt
    // inputs later outputs still need.
    BIBBITY_CHECK(!detail::overlaps(x.data(), x.numel(), out.data(), out.numel()),
                  "conv1d: out must not overlap x");

    const float* px = x.data();
    const float* pw = w.data();
    float* po = out.data();
    for (std::int64_t t = 0; t < seq; ++t) {
        for (std::int64_t c = 0; c < channels; ++c) {
            float sum = 0.0f;
            for (std::int64_t k = 0; k < kernel; ++k) {
                const std::int64_t src = t - (kernel - 1) + k;  // oldest tap first
                if (src >= 0) {                                 // before t = 0: zero padding
                    sum += pw[c * kernel + k] * px[src * channels + c];
                }
            }
            po[t * channels + c] = sum;
        }
    }
}

void conv1d_causal_tail(ConstTensorView x, ConstTensorView w, TensorView out) {
    BIBBITY_CHECK(x.rank() == 2 && w.rank() == 2 && out.rank() == 2,
                  "conv1d_tail: x [K-1+T, C], w [C, K], out [T, C]");
    BIBBITY_CHECK(x.is_contiguous() && w.is_contiguous() && out.is_contiguous(),
                  "conv1d_tail needs contiguous views");
    const std::int64_t channels = x.shape(1);
    const std::int64_t kernel = w.shape(1);
    const std::int64_t seq = out.shape(0);
    BIBBITY_CHECK(w.shape(0) == channels && out.shape(1) == channels,
                  "conv1d_tail: one filter per channel, out [T, C]");
    BIBBITY_CHECK(x.shape(0) == kernel - 1 + seq, "conv1d_tail: x needs K-1 + T rows");
    BIBBITY_CHECK(!detail::overlaps(x.data(), x.numel(), out.data(), out.numel()),
                  "conv1d_tail: out must not overlap x");

    const float* px = x.data();
    const float* pw = w.data();
    float* po = out.data();
    for (std::int64_t t = 0; t < seq; ++t) {
        std::int64_t c = 0;
        if (kernel == 4) {
            // 4 channels at a time. w is [C, 4]: vld4 splits 16 floats into the 4 taps of 4
            // channels. Each lane sums its taps oldest first from 0, as the scalar loop does.
            for (; c + 4 <= channels; c += 4) {
                const float32x4x4_t taps = vld4q_f32(pw + c * 4);
                float32x4_t acc = vdupq_n_f32(0.0f);
                acc = vfmaq_f32(acc, taps.val[0], vld1q_f32(px + (t + 0) * channels + c));
                acc = vfmaq_f32(acc, taps.val[1], vld1q_f32(px + (t + 1) * channels + c));
                acc = vfmaq_f32(acc, taps.val[2], vld1q_f32(px + (t + 2) * channels + c));
                acc = vfmaq_f32(acc, taps.val[3], vld1q_f32(px + (t + 3) * channels + c));
                vst1q_f32(po + t * channels + c, acc);
            }
        }
        for (; c < channels; ++c) {
            float sum = 0.0f;
            for (std::int64_t k = 0; k < kernel; ++k) {
                sum += pw[c * kernel + k] * px[(t + k) * channels + c];
            }
            po[t * channels + c] = sum;
        }
    }
}

}  // namespace bibbity::ops
