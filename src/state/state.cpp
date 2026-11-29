#include "state/state.h"

#include "runtime/check.h"

namespace bibbity {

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
            // Not zeroed: only positions < len are ever read.
            st.kv[l].k = Tensor({max_context, c.n_kv_heads, c.head_dim});
            st.kv[l].v = Tensor({max_context, c.n_kv_heads, c.head_dim});
        }
    }
    return st;
}

}  // namespace bibbity
