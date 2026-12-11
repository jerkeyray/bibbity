#pragma once
// Picks the next token from the logits, reproducibly for a given seed.
//
// Order, on a copy of the logits:
//   1. presence penalty: tokens already generated lose `presence_penalty`
//   2. temperature 0: return the argmax (greedy). Otherwise divide by the temperature.
//   3. top-k: keep the k largest, sorted (partial_sort for small k, nth_element + sort
//      for big k; see sampler.cpp for the measurements)
//   4. softmax over what's left, in double
//   5. top-p: keep the smallest prefix (largest first) whose probability is >= top_p
//   6. sample one with a uniform draw from Rng
//
// Determinism: candidates are ordered by (logit desc, id asc), a strict total order, so the
// kept set and its order don't depend on how the standard library implements
// nth_element or sort. With top-k and top-p both off nothing is sorted and candidates
// stay in id order, which is also fixed.
//
// Memory: every buffer is sized to the vocab once, in the constructor. sample() never
// touches the heap, so a decode step still makes zero allocations.

#include <cstdint>
#include <vector>

#include "runtime/tensor.h"
#include "sample/rng.h"

namespace bibbity {

struct SamplingParams {
    float temperature = 0.0f;       // 0 = greedy
    std::int64_t top_k = 0;         // 0 = off (the whole vocab)
    float top_p = 1.0f;             // 1 = off
    float presence_penalty = 0.0f;  // subtracted once from every token generated so far
    std::uint64_t seed = 0;
};

// Qwen3.5's recommended settings for text, thinking off (model card): temperature 1.0,
// top-p 1.0, top-k 20, presence penalty 2.0.
SamplingParams qwen_recommended(std::uint64_t seed);

class Sampler {
public:
    Sampler(std::int64_t vocab, const SamplingParams& p);

    // The next token. logits: [vocab], contiguous. Updates the RNG.
    std::int32_t sample(ConstTensorView logits);

    // Record a generated token, for the presence penalty. Prompt tokens aren't recorded:
    // the penalty is about the model repeating itself.
    void observe(std::int32_t token);

    // Forget generated tokens and restart the original seeded stream.
    void reset();

    const SamplingParams& params() const { return p_; }

private:
    struct Candidate {
        float logit;
        std::int32_t id;
    };

    SamplingParams p_;
    Rng rng_;
    std::vector<Candidate> cand_;      // [vocab]
    std::vector<double> weight_;       // [vocab]: exp((logit - max) / T), in cand_ order
    std::vector<std::uint8_t> seen_;   // [vocab]: generated at least once
};

}  // namespace bibbity
