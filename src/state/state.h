#pragma once

// Per-sequence generation state (FR-8), the M4 version:
//   - DeltaNet layers: the last K-1 conv inputs and the recurrent state S, fixed size.
//   - Attention layers: a KV cache, one contiguous [capacity, kv_heads, head_dim] buffer
//     per layer, sized from a runtime max context (FR-9). M5 replaces it with the paged
//     layout from the design review; this one exists so greedy decoding doesn't have to
//     recompute the whole prompt for every new token.
//
// Running a prompt through the model with a fresh state, then one token at a time with
// the updated state, gives the same logits as running everything at once (tested).

#include <cstdint>
#include <vector>

#include "loader/config.h"
#include "runtime/tensor.h"

namespace bibbity {

struct DeltaNetState {
    Tensor conv;  // [K-1, qkv_dim]: the last K-1 inputs to the causal conv, oldest first
    Tensor s;     // [heads, k_dim, v_dim]: the recurrent memory, starts at 0
};

struct KVCache {
    Tensor k;              // [capacity, kv_heads, head_dim], after k_norm and RoPE
    Tensor v;              // [capacity, kv_heads, head_dim]
    std::int64_t len = 0;  // positions filled
    std::int64_t capacity() const { return k.shape(0); }
};

struct ModelState {
    std::vector<DeltaNetState> delta;  // indexed by layer; empty for attention layers
    std::vector<KVCache> kv;           // indexed by layer; empty for DeltaNet layers
    std::int64_t pos = 0;              // tokens processed so far = next token's position
};

// A fresh state: zero conv and recurrent state, empty KV caches of `max_context` positions.
ModelState make_state(const ModelConfig& c, std::int64_t max_context);

}  // namespace bibbity
