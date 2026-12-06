#pragma once

// Model layers, built from the ops. Each mixer takes the
// tokens of this call (a prompt chunk, or one token while decoding) plus the sequence's
// state, and updates the state.
//
// Temporaries come from `arena` and are released before returning, so a layer never
// touches the heap. Every weight multiply goes through ops::linear, which picks the GEMV for
// one token and the GEMM for many.

#include <cstdint>
#include <span>

#include "loader/config.h"
#include "model/weights.h"
#include "runtime/arena.h"
#include "runtime/tensor.h"
#include "state/state.h"

namespace bibbity::layers {

// SwiGLU FFN: out = down(silu(gate(x)) * up(x)). x and out are [T, hidden].
void ffn(const MlpWeights& w, ConstTensorView x, TensorView out, Arena& arena);

// Gated full attention for T new tokens. x [T, hidden] is the input_layernorm output and
// positions[t] is token t's absolute position. The new tokens' k and v (after k_norm and
// RoPE) are appended to `cache`; token t attends to every cached position up to itself.
// out [T, hidden] is the mixer output, before the residual add.
void attention_forward(const AttentionWeights& w, const ModelConfig& c, ConstTensorView x,
                       std::span<const std::int64_t> positions, KVCache& cache, TensorView out,
                       Arena& arena);

// Gated DeltaNet (recurrent) for T new tokens, continuing from `state` and updating it.
// x [T, hidden] is the input_layernorm output; out [T, hidden] the mixer output.
void deltanet_forward(const DeltaNetWeights& w, const ModelConfig& c, ConstTensorView x,
                      DeltaNetState& state, TensorView out, Arena& arena);

// Positions per online-softmax block in attend(). Blocks start at position 0.
inline constexpr std::int64_t kAttendBlock = 256;

// Causal attention for T query tokens at positions P..P+T-1 over `cache` (which must already
// hold them): each query reads every cached position up to its own. q [T, H, D] after norm and
// RoPE; o [T, H*D]. Reads each key and value row once per group of query heads sharing it, with
// an online softmax over fixed blocks, threaded. A query's result depends only on its position
// and the cache, never on T or the thread count (src/layers/attend.cpp).
void attend(ConstTensorView q, const KVCache& cache, std::int64_t P, TensorView o, Arena& arena);

// Arena floats attend() can need for T tokens with up to `context` cached positions.
std::int64_t attend_arena_floats(std::int64_t T, std::int64_t context, std::int64_t kv_heads,
                                 std::int64_t heads, std::int64_t head_dim);

// Floats of arena a call with T tokens and up to `context` cached positions can need,
// for the biggest layer. Used to size the workspace.
std::int64_t layer_arena_floats(const ModelConfig& c, std::int64_t T, std::int64_t context);

}  // namespace bibbity::layers
