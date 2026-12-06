// attend(): blocked online-softmax attention over the KV cache.
//   - close to a float64 reference, across block boundaries;
//   - bit-identical whatever the thread count;
//   - each query bit-identical whether computed alone (decode path), in a short chunk (still
//     the decode path) or in a prefill-sized chunk (the other path). That's what keeps
//     speculative decoding and the prefix cache exactly equal to plain decoding.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

#include "layers/layers.h"
#include "runtime/arena.h"
#include "sample/rng.h"
#include "sched/thread_pool.h"
#include "state/state.h"

namespace bibbity {
namespace {

constexpr std::int64_t kKv = 2;
constexpr std::int64_t kHeads = 8;
constexpr std::int64_t kDim = 256;

KVCache random_cache(std::int64_t len, Rng& rng) {
    const std::int64_t blocks = (len + kKvBlock - 1) / kKvBlock;
    KVCache c;
    c.k = Tensor({blocks, kKv, kKvBlock, kDim});
    c.v = Tensor({blocks, kKv, kKvBlock, kDim});
    for (std::int64_t i = 0; i < c.k.numel(); ++i) {
        c.k.data()[i] = static_cast<float>(rng.uniform() * 2 - 1);
        c.v.data()[i] = static_cast<float>(rng.uniform() * 2 - 1);
    }
    c.table.resize(static_cast<std::size_t>(blocks));
    std::iota(c.table.begin(), c.table.end(), 0);
    c.len = len;
    return c;
}

Tensor random_q(std::int64_t T, Rng& rng) {
    Tensor q({T, kHeads, kDim});
    // Scaled up so the softmax is peaked, not flat: that exercises the max and the merges.
    for (std::int64_t i = 0; i < q.numel(); ++i) {
        q.data()[i] = static_cast<float>((rng.uniform() * 2 - 1) * 4);
    }
    return q;
}

Tensor run(const Tensor& q, const KVCache& cache, std::int64_t P) {
    const std::int64_t T = q.shape(0);
    Arena arena(layers::attend_arena_floats(T, cache.len, kKv, kHeads, kDim) + 4096);
    Tensor o({T, kHeads * kDim});
    layers::attend(q.view(), cache, P, o.view(), arena);
    return o;
}

// Row t of `o` (all heads) against a float64 softmax attention.
void expect_close_to_reference(const Tensor& q, const KVCache& cache, std::int64_t P,
                               const Tensor& o) {
    const double scale = 1.0 / std::sqrt(static_cast<double>(kDim));
    for (std::int64_t t = 0; t < q.shape(0); ++t) {
        for (std::int64_t h = 0; h < kHeads; ++h) {
            const std::int64_t g = h / (kHeads / kKv);
            const float* qh = q.data() + (t * kHeads + h) * kDim;
            const std::int64_t S = P + t + 1;
            std::vector<double> w(static_cast<std::size_t>(S));
            double mx = -1e300;
            for (std::int64_t s = 0; s < S; ++s) {
                double d = 0;
                for (std::int64_t i = 0; i < kDim; ++i) d += double(qh[i]) * cache.key(s, g)[i];
                w[static_cast<std::size_t>(s)] = d * scale;
                mx = std::max(mx, d * scale);
            }
            double sum = 0;
            for (double& x : w) sum += (x = std::exp(x - mx));
            for (std::int64_t i = 0; i < kDim; ++i) {
                double want = 0;
                for (std::int64_t s = 0; s < S; ++s) {
                    want += w[static_cast<std::size_t>(s)] / sum * cache.value(s, g)[i];
                }
                const float got = o.data()[t * kHeads * kDim + h * kDim + i];
                ASSERT_NEAR(got, want, 1e-5 * (1 + std::fabs(want)))
                    << "t " << t << ", head " << h << ", dim " << i;
            }
        }
    }
}

bool same_bits(const float* a, const float* b, std::int64_t n) {
    return std::memcmp(a, b, static_cast<std::size_t>(n) * sizeof(float)) == 0;
}

TEST(Attend, MatchesFloat64Reference) {
    Rng rng(41);
    // One position; just under, at and over a block boundary; several blocks; a prefill chunk.
    const struct {
        std::int64_t P, T;
    } cases[] = {{0, 1}, {254, 1}, {255, 1}, {256, 1}, {600, 3}, {0, 20}, {500, 24}};
    for (const auto c : cases) {
        SCOPED_TRACE(::testing::Message() << "P " << c.P << ", T " << c.T);
        const KVCache cache = random_cache(c.P + c.T, rng);
        const Tensor q = random_q(c.T, rng);
        expect_close_to_reference(q, cache, c.P, run(q, cache, c.P));
    }
}

TEST(Attend, SameBitsOnAnyThreadCount) {
    Rng rng(42);
    const KVCache cache = random_cache(1300, rng);
    const Tensor decode_q = random_q(1, rng);
    const Tensor prefill_q = random_q(30, rng);
    sched::set_threads(1);
    const Tensor d1 = run(decode_q, cache, 1299);
    const Tensor p1 = run(prefill_q, cache, 1270);
    sched::set_threads(sched::default_threads());
    const Tensor dn = run(decode_q, cache, 1299);
    const Tensor pn = run(prefill_q, cache, 1270);
    EXPECT_TRUE(same_bits(d1.data(), dn.data(), d1.numel())) << "decode path";
    EXPECT_TRUE(same_bits(p1.data(), pn.data(), p1.numel())) << "prefill path";
}

// 40 queries at positions 700..739, computed three ways: all in one prefill-sized call, in
// chunks of 4 (decode path), and one at a time (decode path).
TEST(Attend, EachQueryIsTheSameAloneOrInAChunk) {
    Rng rng(43);
    constexpr std::int64_t P = 700;
    constexpr std::int64_t T = 40;
    const KVCache cache = random_cache(P + T, rng);
    const Tensor q = random_q(T, rng);
    const Tensor all = run(q, cache, P);
    const std::int64_t row = kHeads * kDim;
    for (std::int64_t chunk : {std::int64_t{1}, std::int64_t{4}}) {
        for (std::int64_t t0 = 0; t0 < T; t0 += chunk) {
            Tensor qc({chunk, kHeads, kDim});
            std::memcpy(qc.data(), q.data() + t0 * row, static_cast<std::size_t>(chunk * row) * 4);
            const Tensor got = run(qc, cache, P + t0);
            ASSERT_TRUE(same_bits(got.data(), all.data() + t0 * row, chunk * row))
                << "chunk " << chunk << ", queries from " << t0;
        }
    }
}

}  // namespace
}  // namespace bibbity
