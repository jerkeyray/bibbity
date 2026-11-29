#pragma once

// The full text model: embedding, 24 layers (DeltaNet or gated attention + SwiGLU FFN, each
// with a residual), final norm, tied output layer. FR-5.

#include <cstdint>
#include <functional>
#include <span>
#include <string_view>
#include <vector>

#include "loader/config.h"
#include "model/weights.h"
#include "runtime/tensor.h"
#include "state/state.h"

namespace bibbity {

// Called with every intermediate, named like the golden dumps ("embed", "layer_03.mixer",
// "final_norm", ...). For tests and tracing; leave empty for normal runs.
using Observer = std::function<void(std::string_view name, ConstTensorView value)>;

// Run `ids` through the model, continuing from `state` (state.pos is the first token's
// position) and updating it. Writes the logits for the last token to `logits` [vocab]:
// only the last position is ever needed for generation, and computing all of them would
// cost a [T, 248320] matmul.
void forward(const ModelWeights& w, const ModelConfig& c, std::span<const std::int32_t> ids,
             ModelState& state, TensorView logits, const Observer& observe = {});

// Index of the largest logit (first one on ties).
std::int32_t argmax(ConstTensorView logits);

// Greedy decoding: prefill the prompt once, then feed back one token at a time, up to
// `max_new` tokens or until `eos` (included in the result). Uses `state` from position 0.
std::vector<std::int32_t> generate_greedy(const ModelWeights& w, const ModelConfig& c,
                                          std::span<const std::int32_t> prompt,
                                          std::int64_t max_new, std::int32_t eos);

}  // namespace bibbity
