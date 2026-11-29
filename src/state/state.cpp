#include "state/state.h"

#include <numeric>

namespace bibbity {

ModelState make_state(const ModelConfig& c, std::int64_t max_context) {
    BIBBITY_CHECK(max_context > 0, "make_state: max_context must be > 0");
    const std::int64_t n_blocks = (max_context + kKvBlock - 1) / kKvBlock;
    ModelState st;
    st.delta.resize(static_cast<std::size_t>(c.n_layers()));
    st.kv.resize(static_cast<std::size_t>(c.n_layers()));
    for (std::int64_t i = 0; i < c.n_layers(); ++i) {
        const auto l = static_cast<std::size_t>(i);
        if (c.layers[l] == LayerType::DeltaNet) {
            st.delta[l].conv = Tensor::zeros({c.conv_kernel - 1, c.lin_qkv_dim()});
            st.delta[l].s = Tensor::zeros({c.lin_v_heads, c.lin_k_dim, c.lin_v_dim});
        } else {
            KVCache& kv = st.kv[l];
            // Not zeroed: only positions < len are ever read.
            kv.k = Tensor({n_blocks, c.n_kv_heads, kKvBlock, c.head_dim});
            kv.v = Tensor({n_blocks, c.n_kv_heads, kKvBlock, c.head_dim});
            kv.table.resize(static_cast<std::size_t>(n_blocks));
            std::iota(kv.table.begin(), kv.table.end(), 0);  // identity until M13
        }
    }
    return st;
}

StateBytes state_bytes(const ModelState& s) {
    StateBytes b;
    for (const KVCache& kv : s.kv) {
        if (kv.k.empty()) continue;
        const std::int64_t per_pos = 2 * kv.kv_heads() * kv.head_dim() * 4;  // k and v, fp32
        b.kv_allocated += kv.capacity() * per_pos;
        b.kv_used += kv.len * per_pos;
    }
    for (const DeltaNetState& d : s.delta) {
        if (d.s.empty()) continue;
        b.deltanet += (d.s.numel() + d.conv.numel()) * 4;
    }
    return b;
}

}  // namespace bibbity
