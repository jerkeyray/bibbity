#include "research/int4.h"

#include <arm_neon.h>

#include <algorithm>
#include <cmath>

#include "ops/gemv_rows.h"

namespace bibbity::research {

namespace {

// Verification batches (up to eight tokens) keep the streaming kernel; longer calls are
// prefill and take the wide path.
constexpr std::int64_t kSmallBatch = 8;

// Try several code assignments, then solve the least-squares scale for
// each. Both polarities let the larger extreme use the extra code (-8).
// Normalizing first keeps the squared-error comparison independent of magnitude.
float fitted_scale(const std::uint16_t* src, float peak) {
    if (peak == 0) return 0;
    float x[64];
    for (int i = 0; i < 64; ++i) x[i] = bf16_to_float(src[i]) / peak;
    float best = 0, scale = 0;
    for (float inverse : {7.f, -7.f, 8.f, -8.f, 9.f, -9.f, 10.f, -10.f}) {
        float cross = 0, norm = 0;
        for (int i = 0; i < 64; ++i) {
            const float q = std::clamp(std::round(x[i] * inverse), -8.f, 7.f);
            cross += x[i] * q;
            norm += q * q;
        }
        // Residual squared norm = ||x||² - (x.q)² / (q.q).
        const float score = cross * cross / norm;
        if (score > best) {
            best = score;
            scale = cross / norm;
        }
    }
    return scale * peak;
}

}  // namespace

Int4Matrix::Int4Matrix(Bf16Matrix w, Int4Scale mode)
    : rows_(w.rows), groups_(w.cols / 64) {
    BIBBITY_CHECK(w.data && rows_ > 0 && rows_ % 4 == 0 && w.cols > 0 && w.cols % 64 == 0,
                  "Int4Matrix needs complete 4 x 64 tiles");
    tiles_.resize(static_cast<std::size_t>(rows_ / 4 * groups_));
    for (std::int64_t r = 0; r < rows_; ++r) {
        for (std::int64_t g = 0; g < groups_; ++g) {
            auto& tile = tiles_[r / 4 * groups_ + g];
            const auto* src = w.data + r * w.cols + g * 64;
            float peak = 0;
            for (int j = 0; j < 64; ++j) {
                const float value = bf16_to_float(src[j]);
                BIBBITY_CHECK(std::isfinite(value), "INT4 requires finite weights");
                peak = std::max(peak, std::abs(value));
            }
            const float scale = mode == Int4Scale::Peak ? peak / 7 : fitted_scale(src, peak);
            tile.scale[r % 4] = scale;
            auto nibble = [&](int j) {
                const float v = scale == 0 ? 0 : bf16_to_float(src[j]) / scale;
                return std::clamp(static_cast<int>(std::round(v)), -8, 7) & 15;
            };
            for (int j = 0; j < 32; ++j) {
                tile.packed[r % 4][j] =
                    static_cast<std::uint8_t>(nibble(j) | (nibble(j + 32) << 4));
            }
        }
    }
}

namespace {

void quantize(const float* x, Int4Matrix::Activation& a) {
    float32x4_t peak = vdupq_n_f32(0);
    for (int j = 0; j < 64; j += 4) peak = vmaxq_f32(peak, vabsq_f32(vld1q_f32(x + j)));
    a.scale = vmaxvq_f32(peak) / 127;
    const float inv = a.scale == 0 ? 0 : 1 / a.scale;
    auto eight = [&](int j) {
        const auto lo = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + j), inv));
        const auto hi = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + j + 4), inv));
        return vmovn_s16(vcombine_s16(vmovn_s32(lo), vmovn_s32(hi)));
    };
    for (int j = 0; j < 64; j += 16) {
        vst1q_s8(a.values + j, vcombine_s8(eight(j), eight(j + 8)));
    }
}

// Leave the signed nibble in the high half of each byte. SDOT therefore
// computes 16 times the dot product. Fold the correction into the scale.
// Even the full sum fits in int32 (64 * 8 * 16 * 127).
inline int32x4_t dot(const std::uint8_t* w, const std::int8_t* x) {
    const auto a = vld1q_u8(w);
    const auto b = vld1q_u8(w + 16);
    const auto mask = vdupq_n_u8(0xf0);
    auto s = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vshlq_n_u8(a, 4)), vld1q_s8(x));
    s = vdotq_s32(s, vreinterpretq_s8_u8(vshlq_n_u8(b, 4)), vld1q_s8(x + 16));
    s = vdotq_s32(s, vreinterpretq_s8_u8(vandq_u8(a, mask)), vld1q_s8(x + 32));
    return vdotq_s32(s, vreinterpretq_s8_u8(vandq_u8(b, mask)), vld1q_s8(x + 48));
}

}  // namespace

void Int4Matrix::matvec(const float* x, float* y, std::vector<Activation>& scratch) const {
    BIBBITY_CHECK(scratch.size() >= static_cast<std::size_t>(groups_), "short INT8 scratch");
    batch<1>(x, y, 0, rows_, scratch.data());
}

void Int4Matrix::unpack_row(std::int64_t row, float* out) const {
    BIBBITY_CHECK(row >= 0 && row < rows_, "INT4 embedding index out of range");
    for (std::int64_t g = 0; g < groups_; ++g) {
        const auto& tile = tiles_[row / 4 * groups_ + g];
        for (int j = 0; j < 64; ++j) {
            const int byte = tile.packed[row % 4][j % 32];
            const int code = j < 32 ? byte & 15 : byte >> 4;
            out[g * 64 + j] = tile.scale[row % 4] * static_cast<float>(code < 8 ? code : code - 16);
        }
    }
}

template <int N>
void Int4Matrix::batch(const float* x, float* y, std::int64_t first, std::int64_t count,
                       Activation* scratch) const {
    for (std::int64_t g = 0; g < groups_ * N; ++g) quantize(x + g * 64, scratch[g]);
    const auto begin = first / 4 * 4;
    const auto n = (first + count + 3) / 4 * 4 - begin;
    auto run = [&](auto lo, auto hi) {
        for (auto r = lo + begin; r < hi + begin; r += 4) {
            float32x4_t sum[N]{};
            const auto* tiles = tiles_.data() + r / 4 * groups_;
            for (std::int64_t g = 0; g < groups_; ++g) {
                const auto& t = tiles[g];
                for (int i = 0; i < N; ++i) {
                    const auto& block = scratch[i * groups_ + g];
                    const auto* a = block.values;
                    const auto ab = vpaddq_s32(dot(t.packed[0], a), dot(t.packed[1], a));
                    const auto cd = vpaddq_s32(dot(t.packed[2], a), dot(t.packed[3], a));
                    const auto dots = vcvtq_f32_s32(vpaddq_s32(ab, cd));
                    const auto scale = vmulq_n_f32(vld1q_f32(t.scale), block.scale / 16);
                    sum[i] = vfmaq_f32(sum[i], dots, scale);
                }
            }
            for (int i = 0; i < N; ++i) {
                if (r >= first && r + 4 <= first + count) {
                    vst1q_f32(y + i * count + (r - first), sum[i]);
                } else {
                    // A reduced MTP vocabulary may include a single extra token.
                    for (int j = 0; j < 4; ++j) {
                        const auto k = r + j - first;
                        if (k >= 0 && k < count) y[i * count + k] = sum[i][j];
                    }
                }
            }
        }
    };
    ops::detail::gemv_rows({"w4a8", n, groups_ * 64}, n / 4 * groups_ * sizeof(Tile), run);
}

// Two tokens' activations for one group, ready for SMMLA: block kb holds eight columns
// of the first token, then the same eight of the second.
struct Int4Matrix::PairBlock {
    float scale[2];
    std::int8_t values[8][16];
};

namespace {

constexpr std::int64_t kWidePass = 64;  // tokens quantized per pass (scratch on the stack)
constexpr int kWideTokens = 8;          // tokens sharing one unpacked tile (four pairs)

// One row tile against up to four token pairs. The integer sum of each (row, token, group)
// is exact, and the float update below is the one batch() applies, in the same group
// order, so every output equals the single-token result bit for bit.
template <int P>
inline void tile_pairs(const std::uint8_t (*packed)[32], const float* tile_scale,
                       const Int4Matrix::PairBlock* blocks, std::int64_t pair_stride,
                       float32x4_t* sum) {
    int32x4_t acc[P][2];
    for (int p = 0; p < P; ++p) acc[p][0] = acc[p][1] = vdupq_n_s32(0);
    const auto mask = vdupq_n_u8(0xf0);
    for (int half = 0; half < 2; ++half) {
        uint8x16_t raw[4];
        for (int r = 0; r < 4; ++r) raw[r] = vld1q_u8(packed[r] + 16 * half);
        // Columns 16*half .. +15 come from the low nibbles, 32 + 16*half .. +15 from the high.
        for (int nib = 0; nib < 2; ++nib) {
            int8x16_t u[4];
            for (int r = 0; r < 4; ++r) {
                const auto shifted = nib == 0 ? vshlq_n_u8(raw[r], 4) : vandq_u8(raw[r], mask);
                u[r] = vreinterpretq_s8_u8(shifted);
            }
            const int kb = nib * 4 + half * 2;  // first 8-column block of these 16 columns
            auto zip = [](int8x16_t a, int8x16_t b, bool hi) {
                const auto a64 = vreinterpretq_s64_s8(a), b64 = vreinterpretq_s64_s8(b);
                return vreinterpretq_s8_s64(hi ? vzip2q_s64(a64, b64) : vzip1q_s64(a64, b64));
            };
            const int8x16_t w01[2] = {zip(u[0], u[1], false), zip(u[0], u[1], true)};
            const int8x16_t w23[2] = {zip(u[2], u[3], false), zip(u[2], u[3], true)};
            for (int p = 0; p < P; ++p) {
                const auto* v = blocks[p * pair_stride].values;
                for (int j = 0; j < 2; ++j) {
                    const auto a = vld1q_s8(v[kb + j]);
                    acc[p][0] = vmmlaq_s32(acc[p][0], w01[j], a);
                    acc[p][1] = vmmlaq_s32(acc[p][1], w23[j], a);
                }
            }
        }
    }
    const auto ws = vld1q_f32(tile_scale);
    for (int p = 0; p < P; ++p) {
        // acc[p][0] = [r0 t0, r0 t1, r1 t0, r1 t1]; acc[p][1] the same for rows 2 and 3.
        const auto t0 = vcvtq_f32_s32(vuzp1q_s32(acc[p][0], acc[p][1]));
        const auto t1 = vcvtq_f32_s32(vuzp2q_s32(acc[p][0], acc[p][1]));
        const auto& b = blocks[p * pair_stride];
        sum[2 * p] = vfmaq_f32(sum[2 * p], t0, vmulq_n_f32(ws, b.scale[0] / 16));
        sum[2 * p + 1] = vfmaq_f32(sum[2 * p + 1], t1, vmulq_n_f32(ws, b.scale[1] / 16));
    }
}

}  // namespace

void Int4Matrix::wide(const float* x, float* y, std::int64_t tokens, std::int64_t first,
                      std::int64_t count) const {
    const std::int64_t cols = groups_ * 64;
    PairBlock blocks[kWidePass / 2 * (max_cols / 64)];
    const auto begin = first / 4 * 4;
    const auto n = (first + count + 3) / 4 * 4 - begin;
    for (std::int64_t t0 = 0; t0 < tokens; t0 += kWidePass) {
        const std::int64_t T = std::min(kWidePass, tokens - t0);
        const std::int64_t pairs = (T + 1) / 2;
        // Quantize and interleave each pair. A missing second token is all zeros.
        auto prepare = [&](int p) {
            for (std::int64_t g = 0; g < groups_; ++g) {
                Activation a[2]{};
                for (int i = 0; i < 2; ++i) {
                    const std::int64_t t = 2 * p + i;
                    if (t < T) quantize(x + (t0 + t) * cols + g * 64, a[i]);
                }
                auto& b = blocks[p * groups_ + g];
                b.scale[0] = a[0].scale;
                b.scale[1] = a[1].scale;
                for (int kb = 0; kb < 8; ++kb) {
                    vst1q_s8(b.values[kb], vcombine_s8(vld1_s8(a[0].values + 8 * kb),
                                                       vld1_s8(a[1].values + 8 * kb)));
                }
            }
        };
        if (pairs * groups_ >= 256) {
            sched::pool().run(static_cast<int>(pairs), prepare, {"w4a8.quant", pairs, cols});
        } else {
            for (int p = 0; p < pairs; ++p) prepare(p);
        }

        // Each task owns a row range and walks it once per eight tokens, so one token
        // block's activations stay in L1 while its rows stream past.
        auto run = [&](auto lo, auto hi) {
            for (std::int64_t q = 0; q < pairs; q += kWideTokens / 2) {
                const int P = static_cast<int>(std::min<std::int64_t>(kWideTokens / 2, pairs - q));
                for (auto r = lo + begin; r < hi + begin; r += 4) {
                    float32x4_t sum[kWideTokens]{};
                    const auto* tiles = tiles_.data() + r / 4 * groups_;
                    for (std::int64_t g = 0; g < groups_; ++g) {
                        const auto* b = blocks + q * groups_ + g;
                        const auto& t = tiles[g];
                        switch (P) {
                            case 4: tile_pairs<4>(t.packed, t.scale, b, groups_, sum); break;
                            case 3: tile_pairs<3>(t.packed, t.scale, b, groups_, sum); break;
                            case 2: tile_pairs<2>(t.packed, t.scale, b, groups_, sum); break;
                            default: tile_pairs<1>(t.packed, t.scale, b, groups_, sum); break;
                        }
                    }
                    for (int i = 0; i < 2 * P; ++i) {
                        const std::int64_t t = 2 * q + i;
                        if (t >= T) break;
                        float* out = y + (t0 + t) * count;
                        if (r >= first && r + 4 <= first + count) {
                            vst1q_f32(out + (r - first), sum[i]);
                        } else {
                            for (int j = 0; j < 4; ++j) {
                                const auto k = r + j - first;
                                if (k >= 0 && k < count) out[k] = sum[i][j];
                            }
                        }
                    }
                }
            }
        };
        // Bytes: the weight range is read once per eight tokens.
        const auto passes = (pairs + kWideTokens / 2 - 1) / (kWideTokens / 2);
        ops::detail::gemv_rows({"w4a8.wide", n, cols}, passes * (n / 4) * groups_ *
                                                           static_cast<std::int64_t>(sizeof(Tile)),
                               run);
    }
}

void Int4Matrix::project(const float* x, float* y, std::int64_t tokens, std::int64_t first,
                         std::int64_t count) const {
    BIBBITY_CHECK(groups_ * 64 <= max_cols && first >= 0 && count > 0 &&
                  first <= rows_ - count && tokens > 0, "invalid W4A8 projection");
    if (tokens > kSmallBatch) {
        wide(x, y, tokens, first, count);
        return;
    }
    Activation scratch[4 * max_cols / 64];
    while (tokens > 0) {
        const int n = tokens >= 4 ? 4 : tokens >= 2 ? 2 : 1;
        if (n == 4) batch<4>(x, y, first, count, scratch);
        else if (n == 2) batch<2>(x, y, first, count, scratch);
        else batch<1>(x, y, first, count, scratch);
        x += n * groups_ * 64;
        y += n * count;
        tokens -= n;
    }
}

}  // namespace bibbity::research

namespace bibbity {

Weight Weight::w4a8(Bf16Matrix src, Int4Scale mode) {
    Weight w;
    w.rows_ = src.rows;
    w.cols_ = src.cols;
    w.format_ = WeightFormat::W4A8;
    w.packed_ = std::make_shared<research::Int4Matrix>(src, mode);
    w.packed_bytes_ = w.packed_->bytes();
    return w;
}

}  // namespace bibbity
