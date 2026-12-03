#pragma once
// R1 experiment 1: checkpoint policies for a hybrid model's prefix cache
// (docs/design/r1-prefix-cache.md). Runs reproducible workloads built from real text tokens
// through prefill_with_cache under each policy and prints a table per workload.

#include <cstdint>
#include <string>
#include <vector>

#include "loader/config.h"
#include "model/weights.h"

namespace bibbity {

struct Workload {
    std::string name;
    std::string what;  // one line, printed above the table
    std::vector<std::vector<std::int32_t>> requests;
};

// Three workloads cut from one long token sequence (needs >= 2,600 tokens):
//   shared-system  a 500-token prefix + 12 different 96-token suffixes
//   few-shot       a 1,000-token template + 12 different 48-token questions
//   multi-turn     6 turns, each the previous prompt + 400 more tokens (400 .. 2,400)
// The shared lengths are deliberately not multiples of any grid step: with 512 and 1,024
// (the first sweep) "every 512" put a checkpoint exactly on the branch point by luck.
std::vector<Workload> make_workloads(const std::vector<std::int32_t>& text);

// Run every workload under every policy (plus a no-cache baseline) and print markdown.
void run_prefix_bench(const ModelWeights& w, const ModelConfig& c,
                      const std::vector<Workload>& workloads);

}  // namespace bibbity
