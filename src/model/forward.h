#pragma once

// The full text model: embedding, 24 layers (DeltaNet or gated attention + SwiGLU FFN, each
// with a residual), final norm, tied output layer.
//
// A prompt goes through in chunks of up to ws.max_chunk tokens, using GEMM even for a
// one-token chunk. A decode step uses GEMV.
//
// Memory: everything a call needs comes from the Workspace (allocated once) and the
// ModelState (allocated once per sequence). A decode step makes zero heap allocations
// (tests/allocation/decode_alloc_test.cpp).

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

// Run `ids` through the model, updating `state` and writing the last token's logits [vocab].
// Uses decode arithmetic for a single token. Multi-token calls use prefill arithmetic.
void forward(const ModelWeights& w, const ModelConfig& c, std::span<const std::int32_t> ids,
             ModelState& state, Workspace& ws, TensorView logits, const Observer& observe = {});

// Ingest prompt tokens, including a singleton prompt or a singleton suffix after resume.
// Qwen3.5-0.8B's logits and state are independent of how its prompt is split into calls.
void prefill(const ModelWeights& w, const ModelConfig& c, std::span<const std::int32_t> ids,
             ModelState& state, Workspace& ws, TensorView logits, const Observer& observe = {});

// forward() that also writes every token's final-norm hidden state to hidden [T, hidden]
// (caller-owned): the input of the MTP block, which needs one row per position.
void forward_hidden(const ModelWeights& w, const ModelConfig& c,
                    std::span<const std::int32_t> ids, ModelState& state, Workspace& ws,
                    TensorView logits, TensorView hidden);

// Like prefill(), also writing every token's final-norm hidden state to hidden [T, hidden].
void prefill_hidden(const ModelWeights& w, const ModelConfig& c,
                    std::span<const std::int32_t> ids, ModelState& state, Workspace& ws,
                    TensorView logits, TensorView hidden);

// Speculative decoding's verification: run a short chunk (1 to ops::kSmallBatchMax tokens)
// and write logits for every position, logits [T, vocab]. Every weight multiply uses the
// small-batch GEMV, so row t is bit-identical to the logits a one-token forward() of ids[t]
// would give after ids[0..t). The arena must have room for T rows of hidden on top of a chunk.
// hidden, if non-empty ([>= T, hidden]), gets the T final-norm rows, as forward_hidden.
void forward_verify(const ModelWeights& w, const ModelConfig& c,
                    std::span<const std::int32_t> ids, ModelState& state, Workspace& ws,
                    TensorView logits, TensorView hidden = TensorView());

// Index of the largest logit (first one on ties).
std::int32_t argmax(ConstTensorView logits);

// Greedy decoding: prefill the prompt once, then feed back one token at a time, up to
// `max_new` tokens or until `eos` (included in the result).
std::vector<std::int32_t> generate_greedy(const ModelWeights& w, const ModelConfig& c,
                                          std::span<const std::int32_t> prompt,
                                          std::int64_t max_new, std::int32_t eos);

}  // namespace bibbity
