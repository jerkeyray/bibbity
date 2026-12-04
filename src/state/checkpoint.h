#pragma once
// A copy of every DeltaNet layer's state at one position: the thing a hybrid model needs to
// resume a sequence there.
//
// The attention layers' KV cache isn't in here: KV for positions [0, p) is valid for any
// resume point p, so it's stored once per token by the prefix cache. DeltaNet state is
// valid only at the exact position it was saved at, so it's stored per checkpoint.
//
// Size (fp32): 18 layers x (16 x 128 x 128 recurrent + 3 x 6144 conv) x 4 B = 20.2 MB.

#include <cstdint>
#include <vector>

#include "state/state.h"

namespace bibbity {

struct StateCheckpoint {
    std::int64_t pos = 0;               // tokens processed when it was saved
    std::vector<DeltaNetState> delta;   // same indexing as ModelState::delta

    std::int64_t bytes() const;
};

// Copy the DeltaNet states out of `s` (allocates; prefill-time only).
StateCheckpoint save_checkpoint(const ModelState& s);

// Copy the DeltaNet states of `s` into `dst`, reusing dst's buffers after the first call
// (no allocation then). For a snapshot taken every speculative decoding step.
void snapshot_into(const ModelState& s, StateCheckpoint& dst);

// Copy a checkpoint's DeltaNet states into `s` (no allocation) and set s.pos. The caller
// restores the attention layers' KV for [0, ckpt.pos) separately.
void restore_checkpoint(const StateCheckpoint& ckpt, ModelState& s);

}  // namespace bibbity
