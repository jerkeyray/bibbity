#include "model/weights.h"

#include "research/int4.h"

#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <utility>

namespace bibbity {

namespace {

constexpr const char* kPrefix = "model.language_model.";

// Loads into `dst` and records the first error. Keeps each weight to one line below.
class Loader {
  public:
    Loader(const Safetensors& st, WeightFormat format, Int4Scale scale)
        : st_(st), format_(format), scale_(scale) {}

    // Names below are relative to this prefix.
    void set_prefix(std::string prefix) { prefix_ = std::move(prefix); }

    // A checkpoint matrix can be borrowed, packed once, or widened to fp32.
    void get(Weight& dst, const std::string& name, std::int64_t rows, std::int64_t cols) {
        if (!error_.empty()) return;
        const TensorInfo* info = st_.find(prefix_ + name);
        const bool borrow = format_ != WeightFormat::F32 && info != nullptr &&
                            info->dtype == DType::BF16 && info->shape.size() == 2 &&
                            info->shape[0] == rows && info->shape[1] == cols &&
                            reinterpret_cast<std::uintptr_t>(info->data.data()) % 2 == 0;
        if (borrow) {
            dst = Weight::bf16(reinterpret_cast<const std::uint16_t*>(info->data.data()), rows,
                               cols);
            // Keep the tiny DeltaNet control projections and optional draft
            // layer in BF16. Only main-model dense matrices use W4A8.
            if (format_ == WeightFormat::W4A8 && prefix_ == kPrefix && rows >= 64) {
                if (rows % 4 || cols % 64 || cols > research::Int4Matrix::max_cols) {
                    error_ = "unsupported W4A8 shape for " + name;
                    return;
                }
                dst = Weight::w4a8(dst.bf16(), scale_);
            }
            return;
        }
        if (format_ == WeightFormat::W4A8) {
            error_ = "W4A8 requires matching BF16 weights for " + prefix_ + name;
            return;
        }
        Tensor t;
        get(t, name, {rows, cols});
        if (error_.empty()) dst = Weight::f32(std::move(t));
    }

    void get(Tensor& dst, const std::string& name, std::initializer_list<std::int64_t> shape,
             std::initializer_list<std::int64_t> as_shape = {}) {
        if (!error_.empty()) {
            return;  // already failed: report the first problem only
        }
        const std::vector<std::int64_t> s(shape);
        const std::vector<std::int64_t> a(as_shape);
        Result<Tensor> t = st_.load_fp32(prefix_ + name, s, a);
        if (!t) {
            error_ = t.error();
            return;
        }
        dst = std::move(t).value();
    }

    const std::string& error() const { return error_; }

  private:
    const Safetensors& st_;
    WeightFormat format_;
    Int4Scale scale_;
    std::string prefix_ = kPrefix;
    std::string error_;
};

void load_mlp(Loader& L, MlpWeights& m, const std::string& p, const ModelConfig& c) {
    L.get(m.gate, p + "gate_proj.weight", c.intermediate, c.hidden);
    L.get(m.up, p + "up_proj.weight", c.intermediate, c.hidden);
    L.get(m.down, p + "down_proj.weight", c.hidden, c.intermediate);
}

void load_attention(Loader& L, AttentionWeights& at, const std::string& a,
                    const ModelConfig& c) {
    L.get(at.q_proj, a + "q_proj.weight", c.q_proj_rows(), c.hidden);
    L.get(at.k_proj, a + "k_proj.weight", c.kv_dim(), c.hidden);
    L.get(at.v_proj, a + "v_proj.weight", c.kv_dim(), c.hidden);
    L.get(at.o_proj, a + "o_proj.weight", c.hidden, c.attn_out_dim());
    L.get(at.q_norm, a + "q_norm.weight", {c.head_dim});
    L.get(at.k_norm, a + "k_norm.weight", {c.head_dim});
}

// The MTP block's names have no "model.language_model." prefix: mtp.fc.weight, mtp.layers.0....
void load_mtp(Loader& L, MtpWeights& m, const ModelConfig& c) {
    L.set_prefix("mtp.");
    L.get(m.norm_embed, "pre_fc_norm_embedding.weight", {c.hidden});
    L.get(m.norm_hidden, "pre_fc_norm_hidden.weight", {c.hidden});
    L.get(m.fc, "fc.weight", c.hidden, 2 * c.hidden);
    m.layer.type = LayerType::Attention;
    L.get(m.layer.input_norm, "layers.0.input_layernorm.weight", {c.hidden});
    L.get(m.layer.post_norm, "layers.0.post_attention_layernorm.weight", {c.hidden});
    load_mlp(L, m.layer.mlp, "layers.0.mlp.", c);
    load_attention(L, m.layer.attn, "layers.0.self_attn.", c);
    L.get(m.final_norm, "norm.weight", {c.hidden});
    L.set_prefix(kPrefix);
}

}  // namespace

Result<ModelWeights> load_weights(const Safetensors& st, const ModelConfig& c,
                                  WeightFormat format, Int4Scale scale) {
    Loader L(st, format, scale);
    ModelWeights w;
    L.get(w.embed, "embed_tokens.weight", c.vocab, c.hidden);
    L.get(w.final_norm, "norm.weight", {c.hidden});

    w.layers.resize(static_cast<std::size_t>(c.n_layers()));
    for (std::int64_t i = 0; i < c.n_layers(); ++i) {
        LayerWeights& lw = w.layers[static_cast<std::size_t>(i)];
        lw.type = c.layers[static_cast<std::size_t>(i)];
        const std::string p = "layers." + std::to_string(i) + ".";
        L.get(lw.input_norm, p + "input_layernorm.weight", {c.hidden});
        L.get(lw.post_norm, p + "post_attention_layernorm.weight", {c.hidden});
        load_mlp(L, lw.mlp, p + "mlp.", c);

        if (lw.type == LayerType::Attention) {
            load_attention(L, lw.attn, p + "self_attn.", c);
        } else {
            const std::string d = p + "linear_attn.";
            DeltaNetWeights& dn = lw.delta;
            L.get(dn.in_proj_qkv, d + "in_proj_qkv.weight", c.lin_qkv_dim(), c.hidden);
            L.get(dn.in_proj_z, d + "in_proj_z.weight", c.lin_v_total(), c.hidden);
            L.get(dn.in_proj_a, d + "in_proj_a.weight", c.lin_v_heads, c.hidden);
            L.get(dn.in_proj_b, d + "in_proj_b.weight", c.lin_v_heads, c.hidden);
            // Depthwise conv weight is stored [C, 1, K]; the middle 1 is in_channels / groups.
            L.get(dn.conv, d + "conv1d.weight", {c.lin_qkv_dim(), 1, c.conv_kernel},
                  {c.lin_qkv_dim(), c.conv_kernel});
            L.get(dn.dt_bias, d + "dt_bias", {c.lin_v_heads});
            L.get(dn.a_log, d + "A_log", {c.lin_v_heads});
            L.get(dn.norm, d + "norm.weight", {c.lin_v_dim});
            L.get(dn.out_proj, d + "out_proj.weight", c.hidden, c.lin_v_total());
        }
    }
    if (st.find("mtp.fc.weight") != nullptr) {
        load_mtp(L, w.mtp.emplace(), c);
    }
    if (!L.error().empty()) {
        return Error{L.error()};
    }
    return w;
}

Result<std::string> find_checkpoint(const std::string& model_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    std::string found;
    int count = 0;
    for (const auto& e : fs::directory_iterator(model_dir, ec)) {
        if (e.path().extension() == ".safetensors") {
            found = e.path().string();
            ++count;
        }
    }
    if (ec) {
        return err("cannot read ", model_dir, ": ", ec.message());
    }
    if (count != 1) {
        return err(model_dir, ": expected exactly one .safetensors file, found ",
                   std::to_string(count));
    }
    return found;
}

}  // namespace bibbity
