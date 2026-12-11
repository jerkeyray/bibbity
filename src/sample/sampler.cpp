#include "sample/sampler.h"

#include <algorithm>
#include <cmath>

#include "runtime/check.h"
#include "runtime/trace.h"

namespace bibbity {

namespace {
// Bigger logit first, then smaller id: no two candidates compare equal.
struct Better {
    template <class C>
    bool operator()(const C& a, const C& b) const {
        return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
    }
};
}  // namespace

SamplingParams qwen_recommended(std::uint64_t seed) {
    SamplingParams p;
    p.temperature = 1.0f;
    p.top_k = 20;
    p.top_p = 1.0f;
    p.presence_penalty = 2.0f;
    p.seed = seed;
    return p;
}

Sampler::Sampler(std::int64_t vocab, const SamplingParams& p)
    : p_(p),
      rng_(p.seed),
      cand_(static_cast<std::size_t>(vocab)),
      weight_(static_cast<std::size_t>(vocab)),
      seen_(static_cast<std::size_t>(vocab), 0) {
    BIBBITY_CHECK(vocab > 0, "sampler: vocab must be > 0");
    BIBBITY_CHECK(p.temperature >= 0.0f, "sampler: temperature must be >= 0");
    BIBBITY_CHECK(p.top_k >= 0, "sampler: top_k must be >= 0");
    BIBBITY_CHECK(p.top_p > 0.0f && p.top_p <= 1.0f, "sampler: top_p must be in (0, 1]");
}

void Sampler::observe(std::int32_t token) {
    BIBBITY_CHECK(token >= 0 && static_cast<std::size_t>(token) < seen_.size(),
                  "sampler: token out of range");
    seen_[static_cast<std::size_t>(token)] = 1;
}

void Sampler::reset() {
    std::fill(seen_.begin(), seen_.end(), 0);
    rng_ = Rng(p_.seed);
}

std::int32_t Sampler::sample(ConstTensorView logits) {
    const auto V = static_cast<std::int64_t>(cand_.size());
    BIBBITY_CHECK(logits.numel() == V, "sampler: logits must have vocab entries");
    BIBBITY_CHECK(logits.is_contiguous(), "sampler: logits must be contiguous");
    const float* l = logits.data();
    BIBBITY_TRACE("sample", V * static_cast<std::int64_t>(sizeof(float)));

    // The penalized logit. Branchless (penalty * 0 or 1): the seen tokens are scattered,
    // so a branch on seen_ would mispredict. x - 0 is exactly x, -inf included.
    const float pen = p_.presence_penalty;
    auto logit = [&](std::int64_t i) {
        return l[i] - pen * static_cast<float>(seen_[static_cast<std::size_t>(i)]);
    };
    // NaN would break the ordering (and means a bug upstream), so it's checked in the one
    // pass that touches every logit anyway.
    bool nan = false;

    // 2. Greedy: the first maximum, like argmax(), in one pass with no copy. The best value
    //    stays in a register; re-reading it from memory each iteration makes every step wait
    //    on the previous one's load (the first version of this took 0.47 ms).
    if (p_.temperature == 0.0f) {
        float best_v = logit(0);
        std::int64_t best = 0;
        nan |= std::isnan(best_v);
        for (std::int64_t i = 1; i < V; ++i) {
            const float x = logit(i);
            nan |= std::isnan(x);
            if (x > best_v) {
                best_v = x;
                best = i;
            }
        }
        BIBBITY_CHECK(!nan, "sampler: NaN logit");
        return static_cast<std::int32_t>(best);
    }

    // 1. Copy with the penalty: the sort below reorders the copy, never the logits.
    for (std::int64_t i = 0; i < V; ++i) {
        const float x = logit(i);
        nan |= std::isnan(x);
        cand_[static_cast<std::size_t>(i)] = Candidate{x, static_cast<std::int32_t>(i)};
    }
    BIBBITY_CHECK(!nan, "sampler: NaN logit");

    // 3. Top-k, then sorted. Measured over 248,320 logits (bench/micro/sampling_bench.cpp):
    //    partial_sort keeps a heap of the k best and drops most logits after one compare
    //    with its top, O(V log k): 0.11 ms at k = 20. nth_element (quickselect) moves
    //    everything around on every pass, O(V) but ~1 ms whatever k is. The heap wins up to
    //    k ~ a few thousand. Without top-k, top-p needs the whole vocab sorted: ~11 ms.
    constexpr std::int64_t kHeapMaxK = 2048;
    const std::int64_t k = p_.top_k > 0 ? std::min(p_.top_k, V) : V;
    const auto first = cand_.begin();
    const auto kept = first + k;
    const bool sorted = k < V || p_.top_p < 1.0f;
    if (k < V && k <= kHeapMaxK) {
        std::partial_sort(first, kept, cand_.end(), Better{});
    } else if (k < V) {
        std::nth_element(first, kept - 1, cand_.end(), Better{});
        std::sort(first, kept, Better{});
    } else if (sorted) {
        std::sort(first, kept, Better{});
    }

    // 4. Softmax with temperature, unnormalized: weight = exp((logit - max) / T). The max
    //    is subtracted so exp never overflows. Doubles, so the sums below don't lose the
    //    tail when there are 248K terms.
    float max = cand_[0].logit;
    if (!sorted) {
        for (std::int64_t i = 1; i < k; ++i) {
            max = std::max(max, cand_[static_cast<std::size_t>(i)].logit);
        }
    }
    BIBBITY_CHECK(std::isfinite(max), "sampler: no finite logit");
    const double inv_t = 1.0 / static_cast<double>(p_.temperature);
    double total = 0.0;
    for (std::int64_t i = 0; i < k; ++i) {
        const auto u = static_cast<std::size_t>(i);
        const double w = std::exp((static_cast<double>(cand_[u].logit) - max) * inv_t);
        weight_[u] = w;
        total += w;
    }

    // 5. Top-p (nucleus): the shortest prefix with probability >= top_p. Always at least
    //    one token.
    std::int64_t n = k;
    if (p_.top_p < 1.0f) {
        const double target = static_cast<double>(p_.top_p) * total;
        double cum = 0.0;
        for (std::int64_t i = 0; i < k; ++i) {
            cum += weight_[static_cast<std::size_t>(i)];
            if (cum >= target) {
                n = i + 1;
                total = cum;
                break;
            }
        }
    }

    // 6. Draw r in [0, total) and walk the cumulative weights. Falling off the end can
    //    only happen by rounding, and then the last kept token is the right answer.
    double r = rng_.uniform() * total;
    for (std::int64_t i = 0; i < n; ++i) {
        r -= weight_[static_cast<std::size_t>(i)];
        if (r < 0.0) return cand_[static_cast<std::size_t>(i)].id;
    }
    return cand_[static_cast<std::size_t>(n - 1)].id;
}

}  // namespace bibbity
