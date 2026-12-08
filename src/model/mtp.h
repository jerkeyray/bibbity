#pragma once

// The MTP (multi-token prediction) block as a draft model.
//
// The checkpoint ships one extra gated-attention layer trained with the model. At position i
// it takes the main model's final-norm hidden state h_i and the token x_{i+1} that follows,
// and predicts x_{i+2}:
//
//   x = fc([rmsnorm(embed(x_{i+1})) | rmsnorm(h_i)])      embedding first
//   y = final_norm(layer(x))                              gated attention + FFN, own KV cache
//   logits = embed · y                                    the main model's (tied) output layer
//
// Its attention reads its own KV cache: one row per position it has absorbed, at the position
// of the hidden state. Teacher-forced on real text its guess equals the main model's greedy
// token ~72% of the time; without the cache, ~55% (tools/mtp_study.py).
//
// A draft chains by feeding y back as the hidden and the drafted token as the next input.

#include <cstdint>
#include <span>

#include "loader/config.h"
#include "model/forward.h"
#include "model/weights.h"
#include "runtime/tensor.h"
#include "state/state.h"

namespace bibbity {

// Run the MTP block on T rows (any T; long inputs go through in ws.max_chunk pieces). Row t
// pairs hidden[t], the final-norm state at position cache.len + t, with next[t], the token at
// the position after it. Appends each row's k and v to `cache` and writes the block's normed
// output to out [T, hidden]: the input to the output layer, and the hidden a chained draft
// feeds back in. w.mtp must be loaded.
void mtp_forward(const ModelWeights& w, const ModelConfig& c, ConstTensorView hidden,
                 std::span<const std::int32_t> next, KVCache& cache, Workspace& ws,
                 TensorView out);

}  // namespace bibbity
