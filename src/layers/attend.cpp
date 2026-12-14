// Causal attention over the KV cache: the score / softmax / weighted-sum core of the gated
// attention layer, without the projections around it.
//
// - Each cached key and value row is read once for all the query heads that share it
//   (4 query heads per KV head here), not once per query head.
// - Online softmax in fixed blocks of kAttendBlock positions. A block computes, for each
//   head, the max m of its scores, l = sum exp(score - m), and acc = sum exp(score - m) * v,
//   all from scratch. Blocks are then merged left to right:
//       m = max(m1, m2),  l = l1 e^(m1-m) + l2 e^(m2-m),  acc = acc1 e^(m1-m) + acc2 e^(m2-m)
//   and the output is acc / l. No score row of length S is ever stored.
// - Blocks start at absolute position 0 and are always merged in order, so a query's result
//   depends only on its position and the cache: the same bits whether it is decoded alone,
//   checked inside a speculative chunk, computed in a prefill of any chunk size, or run on any
//   number of threads.
// - Threads: a prefill-sized call spreads (query token, KV head) pairs over the pool; a
//   decode-sized call has too few of those, so it spreads the blocks of each query instead
//   and merges their partial results afterwards.

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "layers/layers.h"
#include "runtime/check.h"
#include "sched/thread_pool.h"

namespace bibbity::layers {

namespace {

constexpr std::int64_t kMaxGroup = 8;  // query heads per KV head this code handles
constexpr std::int64_t kSplitMaxT = 8;  // decode-sized calls: at most this many query tokens

// q · k over a head: four vector accumulators (16 independent chains), then the same fixed
// reduction every time.
float dot(const float* a, const float* b, std::int64_t n) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
    std::int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

// The partial result of one block, for a group of G heads: m [G], l [G], acc [G, D].
struct Partial {
    float* m;
    float* l;
    float* acc;
};

// Positions [s0, s1) of KV head g against the G query rows at q ([G, D], contiguous).
void block_partial(const float* q, std::int64_t G, std::int64_t D, const KVCache& cache,
                   std::int64_t g, std::int64_t s0, std::int64_t s1, float scale, Partial out) {
    const auto n = static_cast<int>(s1 - s0);
    float sc[kMaxGroup][kAttendBlock];
    for (std::int64_t s = s0; s < s1; ++s) {
        const float* k = cache.key(s, g);  // read from memory once, then from L1 for each head
        for (std::int64_t j = 0; j < G; ++j) sc[j][s - s0] = dot(q + j * D, k, D) * scale;
    }
    for (std::int64_t j = 0; j < G; ++j) {
        float m = sc[j][0];
        for (int i = 1; i < n; ++i) m = std::max(m, sc[j][i]);
        for (int i = 0; i < n; ++i) sc[j][i] -= m;
        vvexpf(sc[j], sc[j], &n);
        float l = 0.0f;
        for (int i = 0; i < n; ++i) l += sc[j][i];
        out.m[j] = m;
        out.l[j] = l;
        std::fill_n(out.acc + j * D, D, 0.0f);
    }
    for (std::int64_t s = s0; s < s1; ++s) {
        const float* v = cache.value(s, g);
        for (std::int64_t j = 0; j < G; ++j) {
            const float p = sc[j][s - s0];
            float* a = out.acc + j * D;
            for (std::int64_t d = 0; d < D; ++d) a[d] += p * v[d];
        }
    }
}

// into = merge(into, b), head by head.
void merge(Partial into, Partial b, std::int64_t G, std::int64_t D) {
    for (std::int64_t j = 0; j < G; ++j) {
        const float m = std::max(into.m[j], b.m[j]);
        const float ca = std::exp(into.m[j] - m);
        const float cb = std::exp(b.m[j] - m);
        into.m[j] = m;
        into.l[j] = into.l[j] * ca + b.l[j] * cb;
        float* a = into.acc + j * D;
        const float* x = b.acc + j * D;
        for (std::int64_t d = 0; d < D; ++d) a[d] = a[d] * ca + x[d] * cb;
    }
}

void finish(Partial p, std::int64_t G, std::int64_t D, float* o) {
    for (std::int64_t j = 0; j < G; ++j) {
        const float inv = 1.0f / p.l[j];
        for (std::int64_t d = 0; d < D; ++d) o[j * D + d] = p.acc[j * D + d] * inv;
    }
}

std::int64_t blocks_for(std::int64_t positions) {
    return (positions + kAttendBlock - 1) / kAttendBlock;
}

}  // namespace

std::int64_t attend_arena_floats(std::int64_t T, std::int64_t context, std::int64_t kv_heads,
                                 std::int64_t heads, std::int64_t head_dim) {
    const std::int64_t group = heads / kv_heads;
    return std::min(T, kSplitMaxT) * kv_heads * blocks_for(context) * group * (head_dim + 2);
}

void attend(ConstTensorView q, const KVCache& cache, std::int64_t P, TensorView o,
            Arena& arena) {
    BIBBITY_CHECK(q.rank() == 3 && q.is_contiguous() && o.is_contiguous(),
                  "attend: q [T, H, D] and o [T, H*D], contiguous");
    const std::int64_t T = q.shape(0);
    const std::int64_t H = q.shape(1);
    const std::int64_t D = q.shape(2);
    const std::int64_t KV = cache.kv_heads();
    const std::int64_t G = H / KV;
    BIBBITY_CHECK(D == cache.head_dim() && H % KV == 0 && G <= kMaxGroup,
                  "attend: heads must divide into groups of at most 8 per KV head");
    BIBBITY_CHECK(o.numel() == T * H * D, "attend: o must be [T, H*D]");
    BIBBITY_CHECK(P + T <= cache.len, "attend: the cache must hold every position attended");
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    sched::ThreadPool& pool = sched::pool();
    const float* pq = q.data();
    float* po = o.data();

    if (T * KV >= 2 * pool.size() || T > kSplitMaxT) {
        // Prefill-sized: one task per (query token, KV head), each merging its blocks in order
        // as it goes. Later tokens see more positions, so dynamic claiming balances the load.
        auto task = [&](int i) {
            const std::int64_t t = i / KV;
            const std::int64_t g = i % KV;
            float m[2][kMaxGroup];
            float l[2][kMaxGroup];
            float acc[2][kMaxGroup * 256];
            BIBBITY_CHECK(D <= 256, "attend: head_dim up to 256");
            Partial run{m[0], l[0], acc[0]};
            Partial blk{m[1], l[1], acc[1]};
            const float* qg = pq + (t * H + g * G) * D;
            const std::int64_t S = P + t + 1;
            for (std::int64_t b = 0; b < blocks_for(S); ++b) {
                const std::int64_t s0 = b * kAttendBlock;
                const std::int64_t s1 = std::min(S, s0 + kAttendBlock);
                block_partial(qg, G, D, cache, g, s0, s1, scale, b == 0 ? run : blk);
                if (b > 0) merge(run, blk, G, D);
            }
            finish(run, G, D, po + t * H * D + g * G * D);
        };
        pool.run(static_cast<int>(T * KV), task, {"attention", 0, 0});
        return;
    }

    // Decode-sized: spread every (query token, KV head, block) over the pool, keep each
    // block's partial, then merge them in order. The same partials, merged in the same order,
    // as the prefill path computes.
    const Arena::Mark mark = arena.mark();
    const std::int64_t nb_max = blocks_for(P + T);
    const std::int64_t slot = G * (D + 2);
    const TensorView parts = arena.alloc({T * KV * nb_max * slot});
    auto part = [&](std::int64_t t, std::int64_t g, std::int64_t b) {
        float* base = parts.data() + ((t * KV + g) * nb_max + b) * slot;
        return Partial{base, base + G, base + 2 * G};
    };
    const std::int64_t items = T * KV * nb_max;
    auto task = [&](int i) {
        const std::int64_t b = i % nb_max;
        const std::int64_t g = (i / nb_max) % KV;
        const std::int64_t t = i / (nb_max * KV);
        const std::int64_t S = P + t + 1;
        const std::int64_t s0 = b * kAttendBlock;
        if (s0 >= S) return;  // this query has fewer blocks
        block_partial(pq + (t * H + g * G) * D, G, D, cache, g, s0,
                      std::min(S, s0 + kAttendBlock), scale, part(t, g, b));
    };
    pool.run(static_cast<int>(items), task, {"attention", 0, 0});
    for (std::int64_t t = 0; t < T; ++t) {
        for (std::int64_t g = 0; g < KV; ++g) {
            const Partial run = part(t, g, 0);
            for (std::int64_t b = 1; b < blocks_for(P + t + 1); ++b) {
                merge(run, part(t, g, b), G, D);
            }
            finish(run, G, D, po + t * H * D + g * G * D);
        }
    }
    arena.release(mark);
}

}  // namespace bibbity::layers
