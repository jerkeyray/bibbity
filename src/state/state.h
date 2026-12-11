#pragma once

// Per-sequence generation state:
//   - DeltaNet layers: the last K-1 conv inputs and the recurrent state S. Fixed size,
//     whatever the context length.
//   - Attention layers: a paged KV cache. Positions live in fixed-size blocks; a block
//     table maps logical block i (positions i*B .. i*B+B-1) to a physical block. The table
//     is always the identity (the prefix cache copies KV rather than sharing blocks); the
//     indirection would let sequences share blocks without changing how attention reads.
//
// Sized from a runtime max context, never the model's 262K.

#include <cstdint>
#include <vector>

#include "loader/config.h"
#include "runtime/check.h"
#include "runtime/tensor.h"

namespace bibbity {

// Tokens per KV block. 16 keeps the last, partly filled block small.
inline constexpr std::int64_t kKvBlock = 16;

struct DeltaNetState {
    Tensor conv;  // [K-1, qkv_dim]: the last K-1 inputs to the causal conv, oldest first
    Tensor s;     // [heads, k_dim, v_dim]: the recurrent memory, starts at 0

    // Optional, empty by default: a ring of the last R tokens' recurrence inputs per head,
    // [R, heads, k_dim + v_dim + 2] = (k, v, decay, beta). Enough to rebuild a head's state
    // by replaying those tokens (research/lossy_checkpoint.h). Filled by the layer when
    // allocated (enable_recurrence_log).
    Tensor log;
    Tensor conv_log;          // [R, qkv_dim]: the same tokens' pre-conv inputs, for the conv state
    std::int64_t logged = 0;  // tokens written this sequence; modulo capacity gives the next slot
};


// One attention layer's cache for one sequence.
// Storage per physical block: [kv_heads, kKvBlock, head_dim]. Within a block, one KV
// head's positions are contiguous, so attention streams them in order.
struct KVCache {
    Tensor k;  // [n_blocks, kv_heads, kKvBlock, head_dim], after k_norm + RoPE
    Tensor v;  // [n_blocks, kv_heads, kKvBlock, head_dim]
    std::vector<std::int32_t> table;  // logical block -> physical block
    std::int64_t len = 0;             // positions filled

    std::int64_t capacity() const { return static_cast<std::int64_t>(table.size()) * kKvBlock; }
    std::int64_t kv_heads() const { return k.shape(1); }
    std::int64_t head_dim() const { return k.shape(3); }

    // Where position `pos` of KV head `h` lives.
    std::int64_t offset(std::int64_t pos, std::int64_t h) const {
        const std::int64_t block = table[static_cast<std::size_t>(pos / kKvBlock)];
        return ((block * kv_heads() + h) * kKvBlock + pos % kKvBlock) * head_dim();
    }
    float* key(std::int64_t pos, std::int64_t h) { return k.data() + offset(pos, h); }
    float* value(std::int64_t pos, std::int64_t h) { return v.data() + offset(pos, h); }
    const float* key(std::int64_t pos, std::int64_t h) const { return k.data() + offset(pos, h); }
    const float* value(std::int64_t pos, std::int64_t h) const { return v.data() + offset(pos, h); }
};

struct ModelState {
    std::vector<DeltaNetState> delta;  // indexed by layer; empty for attention layers
    std::vector<KVCache> kv;           // indexed by layer; empty for DeltaNet layers
    std::int64_t pos = 0;              // tokens processed so far = next token's position
};

// An empty paged KV cache for one attention layer, holding `max_context` positions (rounded
// up to whole blocks).
KVCache make_kv_cache(const ModelConfig& c, std::int64_t max_context);

// A fresh state: zero conv and recurrent state, empty KV caches holding `max_context`
// positions (rounded up to whole blocks).
ModelState make_state(const ModelConfig& c, std::int64_t max_context);

// Back to an empty sequence without reallocating: position 0, empty KV caches, zero DeltaNet
// state and conv rows.
void reset_state(ModelState& s);

// Allocate every DeltaNet layer's recurrence log with room for the last `tokens` tokens.
void enable_recurrence_log(ModelState& s, std::int64_t tokens);

// A full copy: every KV block, the block tables, every DeltaNet state, the position.
// Allocates; for experiments and tests, not the decode loop.
ModelState clone_state(const ModelState& s);

// Memory accounting.
struct StateBytes {
    std::int64_t kv_allocated = 0;  // whole cache, all attention layers
    std::int64_t kv_used = 0;       // positions filled so far
    std::int64_t deltanet = 0;      // recurrent + conv state, all DeltaNet layers (fixed)
};
StateBytes state_bytes(const ModelState& s);

}  // namespace bibbity
