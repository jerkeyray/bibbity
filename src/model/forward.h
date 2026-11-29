#pragma once

// The full text model: embedding, 24 layers (DeltaNet or gated attention + SwiGLU FFN, each
// with a residual), final norm, tied output layer. FR-5.
//
// Prefill and decode are the same code with a different token count: a prompt goes through
// in chunks of up to ws.max_chunk tokens, a decode step is one token. Layers dispatch
// per shape (ops::linear: matmul for a chunk, matvec for one token), so the fast GEMM (M8)
// and GEMV (M7) slot in underneath without changing this file.
//
// Memory: everything a call needs comes from the Workspace (allocated once) and the
// ModelState (allocated once per sequence). A decode step makes zero heap allocations
// (PR-3, enforced by tests/allocation/decode_alloc_test.cpp).

#include <cstdint>
#include <functional>
#include <span>
#include <string_view>
#include <vector>

#include "loader/config.h"
#include "model/weights.h"
#include "runtime/arena.h"
#include "runtime/tensor.h"
#include "state/state.h"

namespace bibbity {

// Tokens per prefill chunk. Chunking bounds the arena (FFN activations are T x 3584) and
// is exact: a prompt in chunks gives the same logits, bit for bit, as all at once.
inline constexpr std::int64_t kDefaultChunk = 256;

// Scratch for one forward call at a time: the arena and a positions buffer, both sized
// once from the max chunk and the max context.
struct Workspace {
    Arena arena;
    std::vector<std::int64_t> positions;
    std::int64_t max_chunk = 0;
    std::int64_t max_context = 0;
};
Workspace make_workspace(const ModelConfig& c, std::int64_t max_chunk, std::int64_t max_context);

// Called with every intermediate, named like the golden dumps ("embed", "layer_03.mixer",
// "final_norm", ...). For tests and tracing; only allowed when the whole call fits in one
// chunk (the golden arrays cover the whole prompt). Leave empty for normal runs.
using Observer = std::function<void(std::string_view name, ConstTensorView value)>;

// Run `ids` through the model, continuing from `state` (state.pos is the first token's
// position) and updating it. Writes the logits for the last token to `logits` [vocab]:
// generation only ever needs the last position, and all of them would be a [T, 248320]
// matmul.
void forward(const ModelWeights& w, const ModelConfig& c, std::span<const std::int32_t> ids,
             ModelState& state, Workspace& ws, TensorView logits, const Observer& observe = {});

// Index of the largest logit (first one on ties).
std::int32_t argmax(ConstTensorView logits);

// Greedy decoding: prefill the prompt once, then feed back one token at a time, up to
// `max_new` tokens or until `eos` (included in the result).
std::vector<std::int32_t> generate_greedy(const ModelWeights& w, const ModelConfig& c,
                                          std::span<const std::int32_t> prompt,
                                          std::int64_t max_new, std::int32_t eos);

}  // namespace bibbity
