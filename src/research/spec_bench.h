#pragma once
// Speculative decoding with recurrent-state rollback: greedy vs speculative (prompt-lookup
// drafts, k = 3, 5, 7) with both rollbacks, on one prompt. Prints markdown: decode speed,
// how many drafts were accepted, and where the time went (verify, snapshot, rollback).

#include <cstdint>
#include <span>

#include "loader/config.h"
#include "model/weights.h"

namespace bibbity {

void run_spec_bench(const ModelWeights& w, const ModelConfig& c,
                    std::span<const std::int32_t> prompt, std::int64_t max_new);

}  // namespace bibbity
