#pragma once

// Model layers built from the M1 ops. Naive and single-threaded. Each mixer takes the
// tokens of this call (a whole prompt, or one token while decoding) plus the sequence's
// state, and updates the state. These allocate their temporaries; the scratch arena that
// removes that comes at M5 (PR-3 is about decode).

#include <cstdint>
#include <span>

#include "loader/config.h"
#include "model/weights.h"
#include "runtime/tensor.h"
#include "state/state.h"

namespace bibbity::layers {

// SwiGLU FFN: out = down(silu(gate(x)) * up(x)). x and out are [T, hidden].
void ffn(const MlpWeights& w, ConstTensorView x, TensorView out);

// Gated full attention for T new tokens. x [T, hidden] is the input_layernorm output and
// positions[t] is token t's absolute position. The new tokens' k and v (after k_norm and
// RoPE) are appended to `cache`; token t attends to every cached position up to itself.
// out [T, hidden] is the mixer output, before the residual add.
void attention_forward(const AttentionWeights& w, const ModelConfig& c, ConstTensorView x,
                       std::span<const std::int64_t> positions, KVCache& cache, TensorView out);

// attention_forward with a fresh cache: a whole prompt, nothing before it.
void attention_prefill(const AttentionWeights& w, const ModelConfig& c, ConstTensorView x,
                       std::span<const std::int64_t> positions, TensorView out);

// Gated DeltaNet (recurrent) for T new tokens, continuing from `state` and updating it.
// x [T, hidden] is the input_layernorm output; out [T, hidden] the mixer output.
void deltanet_forward(const DeltaNetWeights& w, const ModelConfig& c, ConstTensorView x,
                      DeltaNetState& state, TensorView out);

}  // namespace bibbity::layers
