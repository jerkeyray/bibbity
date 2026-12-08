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
//
// The draft's output layer can be cut down to the first N token ids. The tied embedding is
// [vocab, hidden], so its first N rows are one contiguous block: no copy, no id map, and N/vocab
// of the 508 MB (bf16) read per draft token. Byte-level BPE numbers merges in the order it
// learned them, most frequent first, so the low ids are the common tokens: with N = 32K the
// greedy token is among them ~92% of the time on chat replies. Ids outside the cut that a reply
// can't do without (the end-of-turn token) are scored on their own.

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

// The draft token for one MTP output row y [hidden]: the argmax of embed · y over ids
// [0, vocab_n) and `extra` (an id >= vocab_n, or -1 for none). vocab_n = vocab gives exactly
// argmax(logits). scratch: [>= vocab_n + 1] floats.
std::int32_t mtp_draft_token(const ModelWeights& w, ConstTensorView y, std::int64_t vocab_n,
                             std::int32_t extra, TensorView scratch);

}  // namespace bibbity
