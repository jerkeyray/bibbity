#pragma once

// Model layers built from the M1 ops. Naive, single-threaded, prefill-shaped (all tokens
// of a prompt at once, no caches yet: those come at M5). These allocate their temporaries;
// the scratch arena that removes that comes at M5 (PR-3 is about decode).

#include <cstdint>
#include <span>

#include "loader/config.h"
#include "model/weights.h"
#include "runtime/tensor.h"

namespace bibbity::layers {

// SwiGLU FFN: out = down(silu(gate(x)) * up(x)). x and out are [T, hidden].
void ffn(const MlpWeights& w, ConstTensorView x, TensorView out);

// Gated full attention over a whole prompt. x [T, hidden] is the input_layernorm output;
// positions[t] is token t's position (for RoPE). out [T, hidden] is the mixer output,
// before the residual add. Causal: token t attends to tokens 0..t.
void attention_prefill(const AttentionWeights& w, const ModelConfig& c, ConstTensorView x,
                       std::span<const std::int64_t> positions, TensorView out);

}  // namespace bibbity::layers
