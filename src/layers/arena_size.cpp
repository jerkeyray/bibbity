// How much arena the layers need: kept next to nothing but itself so it's easy to find
// when a layer's allocations change. Each term mirrors that layer's arena.alloc calls.

#include <algorithm>

#include "layers/layers.h"

namespace bibbity::layers {

std::int64_t layer_arena_floats(const ModelConfig& c, std::int64_t T, std::int64_t context) {
    // Mirrors the arena.alloc calls in ffn.cpp, attention.cpp and deltanet.cpp (each rounded up to
    // a 32-float line, so add a line of slack per allocation). Checked by Arena's overflow check in
    // every test run.
    constexpr std::int64_t kSlack = 16 * 32;
    const std::int64_t ffn = 2 * T * c.intermediate;
    const std::int64_t HD = c.n_heads * c.head_dim;
    const std::int64_t KVD = c.n_kv_heads * c.head_dim;
    const std::int64_t attn =
        T * (2 * HD + 2 * KVD + 3 * HD) +
        attend_arena_floats(T, context, c.n_kv_heads, c.n_heads, c.head_dim);
    const std::int64_t C = c.lin_qkv_dim();
    const std::int64_t HV = c.lin_v_heads * c.lin_v_dim;
    const std::int64_t HK = c.lin_k_heads * c.lin_k_dim;
    const std::int64_t dnet =
        2 * (c.conv_kernel - 1 + T) * C + T * (2 * HK + 3 * HV + 2 * c.lin_v_heads) + c.lin_v_dim;
    return std::max({ffn, attn, dnet}) + kSlack;
}

}  // namespace bibbity::layers
