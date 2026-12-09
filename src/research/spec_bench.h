#pragma once
// Speculative decoding vs greedy on one prompt: prompt-lookup drafts, MTP drafts (if the
// checkpoint has the block) with the full and the cut draft vocabulary, and both drafters
// together. Prints markdown: decode speed, how many drafts were accepted, and where the time
// went (draft, verify, snapshot, rollback).
//
// The machine's speed drifts by tens of percent over minutes (heat, other load), so greedy is
// timed right before every speculative run and each speedup is a ratio of neighbors. With
// reps > 1 each row is run that many times; the table shows the median speedup, its range, and
// the best tok/s.

#include <cstdint>
#include <span>

#include "loader/config.h"
#include "model/weights.h"

namespace bibbity {

void run_spec_bench(const ModelWeights& w, const ModelConfig& c,
                    std::span<const std::int32_t> prompt, std::int64_t max_new, int reps = 3);

}  // namespace bibbity
