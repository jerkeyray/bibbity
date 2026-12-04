#pragma once
// Smaller DeltaNet checkpoints.
//
// A checkpoint is 18 layers x (16 heads x 128 x 128 fp32 = 64 KiB each + 72 KiB conv)
// = 20.2 MB. Two lossy ways to shrink it:
//   - bf16 state: round each recurrent state value to bf16 (half the bytes).
//   - ragged: keep the recurrent state only for heads with long memory. A head's decay
//     multiplies its state by exp(g) < 1 every token; heads with a short horizon forget
//     their state within a few tokens anyway, so restore them as zero.
// The conv state (3 rows per layer, 1.3 MB in all) is always kept exactly.
//
// Head horizons come from real text, not the static decay: the decay depends on the input,
// so measure_horizons() runs a prompt and averages g = log(decay) per head.
//
// This models what a packed lossy checkpoint would restore to (degrade_state) and how many
// bytes it would take (lossy_bytes); it doesn't implement the packed format itself.

#include <cstdint>
#include <span>
#include <vector>

#include "loader/config.h"
#include "model/weights.h"
#include "state/state.h"

namespace bibbity {

// Per DeltaNet layer, per head: horizon in tokens, 1 / (1 - exp(mean g)). Attention
// layers have an empty row.
using HeadHorizons = std::vector<std::vector<double>>;

HeadHorizons measure_horizons(const ModelWeights& w, const ModelConfig& c,
                              std::span<const std::int32_t> tokens);

// Which heads keep their recurrent state: the `fraction` of all DeltaNet heads with the
// longest horizons (ties by layer, then head). Same shape as the horizons.
using HeadMask = std::vector<std::vector<bool>>;
HeadMask keep_longest(const HeadHorizons& h, double fraction);

// fp32 -> bf16 -> fp32, rounding to nearest, ties to even (what a bf16 store would keep).
float round_to_bf16(float x);

// Turn an exact state into what a lossy checkpoint of it would restore to: dropped heads'
// recurrent state zeroed, kept heads rounded to bf16 if `bf16`. Conv state untouched.
void degrade_state(ModelState& s, const HeadMask& keep, bool bf16);

// Bytes a lossy checkpoint would store: kept heads' state (fp32 or bf16) + exact conv.
std::int64_t lossy_bytes(const ModelConfig& c, const HeadMask& keep, bool bf16);

// Ragged with replay: instead of a head's 128 x 128 state, store its last R tokens' recurrence
// inputs (k, v, decay, beta: 258 values per token) and rebuild the state on restore by
// replaying them from zero. Pays only while R < ~63 tokens, and is close only for heads whose
// memory is much shorter than R.

// Heads whose horizon is at most `max_horizon` tokens.
HeadMask heads_with_horizon_at_most(const HeadHorizons& h, double max_horizon);

// Rebuild the state of the heads in `replay` from the last `tokens` entries of the recurrence
// log (enable_recurrence_log), starting from zero. With tokens = 0 the heads are zeroed. If the
// log reaches back to position 0 the result equals the real state bit for bit. bf16: round
// the logged inputs to bf16 first, as a bf16 log would store them.
void replay_heads(ModelState& s, const HeadMask& replay, std::int64_t tokens, bool bf16);

// Bytes of a checkpoint that keeps `keep` heads' state and `replay` heads' last `tokens`
// inputs, in fp32 or bf16, plus the exact conv state.
std::int64_t replay_bytes(const ModelConfig& c, const HeadMask& keep, const HeadMask& replay,
                          std::int64_t tokens, bool bf16);

// The experiment: horizons calibrated on `calib`, drift measured on `eval` (needs >= 3,300
// tokens). Prints markdown.
void run_lossy_checkpoint_sweep(const ModelWeights& w, const ModelConfig& c,
                                std::span<const std::int32_t> calib,
                                std::span<const std::int32_t> eval);

}  // namespace bibbity
