#include "state/state.h"

#include <algorithm>
#include <numeric>

namespace bibbity {

KVCache make_kv_cache(const ModelConfig& c, std::int64_t max_context) {
    BIBBITY_CHECK(max_context > 0, "make_kv_cache: max_context must be > 0");
    const std::int64_t n_blocks = (max_context + kKvBlock - 1) / kKvBlock;
    KVCache kv;
    // Not zeroed: only positions < len are ever read.
    kv.k = Tensor({n_blocks, c.n_kv_heads, kKvBlock, c.head_dim});
    kv.v = Tensor({n_blocks, c.n_kv_heads, kKvBlock, c.head_dim});
    kv.table.resize(static_cast<std::size_t>(n_blocks));
    std::iota(kv.table.begin(), kv.table.end(), 0);  // identity: no sharing yet
    return kv;
}

ModelState make_state(const ModelConfig& c, std::int64_t max_context) {
    BIBBITY_CHECK(max_context > 0, "make_state: max_context must be > 0");
    ModelState st;
    st.delta.resize(static_cast<std::size_t>(c.n_layers()));
    st.kv.resize(static_cast<std::size_t>(c.n_layers()));
    for (std::int64_t i = 0; i < c.n_layers(); ++i) {
        const auto l = static_cast<std::size_t>(i);
        if (c.layers[l] == LayerType::DeltaNet) {
            st.delta[l].conv = Tensor::zeros({c.conv_kernel - 1, c.lin_qkv_dim()});
            st.delta[l].s = Tensor::zeros({c.lin_v_heads, c.lin_k_dim, c.lin_v_dim});
        } else {
            st.kv[l] = make_kv_cache(c, max_context);
        }
    }
    return st;
}

void reset_state(ModelState& s) {
    s.pos = 0;
    for (KVCache& kv : s.kv) kv.len = 0;
    for (DeltaNetState& d : s.delta) {
        if (d.s.empty()) continue;
        std::fill_n(d.s.data(), d.s.numel(), 0.0f);
        std::fill_n(d.conv.data(), d.conv.numel(), 0.0f);
        d.logged = 0;
    }
}

void enable_recurrence_log(ModelState& s, std::int64_t tokens) {
    BIBBITY_CHECK(tokens > 0, "enable_recurrence_log: need room for at least one token");
    for (DeltaNetState& d : s.delta) {
        if (d.s.empty()) continue;
        const std::int64_t heads = d.s.shape(0);
        const std::int64_t width = d.s.shape(1) + d.s.shape(2) + 2;
        d.log = Tensor::zeros({tokens, heads, width});
        d.conv_log = Tensor::zeros({tokens, d.conv.shape(1)});
        d.logged = 0;
    }
}

ModelState clone_state(const ModelState& s) {
    ModelState c;
    c.pos = s.pos;
    c.delta.resize(s.delta.size());
    c.kv.resize(s.kv.size());
    for (std::size_t l = 0; l < s.delta.size(); ++l) {
        if (!s.delta[l].s.empty()) {
            c.delta[l].conv = s.delta[l].conv.clone();
            c.delta[l].s = s.delta[l].s.clone();
            if (!s.delta[l].log.empty()) c.delta[l].log = s.delta[l].log.clone();
            if (!s.delta[l].conv_log.empty()) c.delta[l].conv_log = s.delta[l].conv_log.clone();
            c.delta[l].logged = s.delta[l].logged;
        }
        if (!s.kv[l].k.empty()) {
            c.kv[l].k = s.kv[l].k.clone();
            c.kv[l].v = s.kv[l].v.clone();
            c.kv[l].table = s.kv[l].table;
            c.kv[l].len = s.kv[l].len;
        }
    }
    return c;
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
