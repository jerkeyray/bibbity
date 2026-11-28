#include "loader/config.h"

#include <cstdio>
#include <memory>
#include <utility>

#include "loader/json.h"

namespace bibbity {

namespace {

Error missing(std::string_view key) {
    return err("config.json: missing or wrong-typed key \"", std::string(key), "\"");
}

// Required positive integer.
Result<std::int64_t> get_int(const json::Value& obj, std::string_view key) {
    const json::Value* v = obj.find(key);
    if (v == nullptr || !v->is_integer() || v->as_int64() <= 0) {
        return missing(key);
    }
    return v->as_int64();
}

Result<double> get_number(const json::Value& obj, std::string_view key) {
    const json::Value* v = obj.find(key);
    if (v == nullptr || !v->is_number()) {
        return missing(key);
    }
    return v->as_number();
}

}  // namespace

// The macro keeps each field one line: assign on success, return the error otherwise.
#define BIBBITY_TRY_ASSIGN(dst, expr)       \
    do {                                    \
        auto result_ = (expr);              \
        if (!result_) {                     \
            return Error{result_.error()};  \
        }                                   \
        (dst) = std::move(result_).value(); \
    } while (0)

Result<ModelConfig> parse_config(std::string_view json_text) {
    Result<json::Value> doc = json::parse(json_text);
    if (!doc) {
        return err("config.json: ", doc.error());
    }
    const json::Value* text = doc.value().find("text_config");
    const json::Value& t = text != nullptr ? *text : doc.value();
    if (!t.is_object()) {
        return err("config.json: expected an object");
    }

    ModelConfig c;
    BIBBITY_TRY_ASSIGN(c.hidden, get_int(t, "hidden_size"));
    BIBBITY_TRY_ASSIGN(c.intermediate, get_int(t, "intermediate_size"));
    BIBBITY_TRY_ASSIGN(c.vocab, get_int(t, "vocab_size"));
    BIBBITY_TRY_ASSIGN(c.n_heads, get_int(t, "num_attention_heads"));
    BIBBITY_TRY_ASSIGN(c.n_kv_heads, get_int(t, "num_key_value_heads"));
    BIBBITY_TRY_ASSIGN(c.head_dim, get_int(t, "head_dim"));
    BIBBITY_TRY_ASSIGN(c.lin_k_heads, get_int(t, "linear_num_key_heads"));
    BIBBITY_TRY_ASSIGN(c.lin_v_heads, get_int(t, "linear_num_value_heads"));
    BIBBITY_TRY_ASSIGN(c.lin_k_dim, get_int(t, "linear_key_head_dim"));
    BIBBITY_TRY_ASSIGN(c.lin_v_dim, get_int(t, "linear_value_head_dim"));
    BIBBITY_TRY_ASSIGN(c.conv_kernel, get_int(t, "linear_conv_kernel_dim"));
    double eps = 0.0;
    BIBBITY_TRY_ASSIGN(eps, get_number(t, "rms_norm_eps"));
    if (!(eps > 0.0)) {
        return err("config.json: rms_norm_eps must be > 0");
    }
    c.rms_eps = static_cast<float>(eps);

    // layer_types: the order of DeltaNet and attention layers.
    const json::Value* types = t.find("layer_types");
    if (types == nullptr || !types->is_array() || types->as_array().empty()) {
        return missing("layer_types");
    }
    for (const json::Value& v : types->as_array()) {
        if (!v.is_string()) {
            return missing("layer_types");
        }
        if (v.as_string() == "linear_attention") {
            c.layers.push_back(LayerType::DeltaNet);
        } else if (v.as_string() == "full_attention") {
            c.layers.push_back(LayerType::Attention);
        } else {
            return err("config.json: unknown layer type \"", v.as_string(), "\"");
        }
    }
    std::int64_t n_layers = 0;
    BIBBITY_TRY_ASSIGN(n_layers, get_int(t, "num_hidden_layers"));
    if (n_layers != c.n_layers()) {
        return err("config.json: num_hidden_layers (", std::to_string(n_layers),
                   ") doesn't match layer_types length (", std::to_string(c.n_layers()), ")");
    }

    // RoPE: theta and the fraction of each head that rotates.
    const json::Value* rope = t.find("rope_parameters");
    if (rope == nullptr || !rope->is_object()) {
        return missing("rope_parameters");
    }
    BIBBITY_TRY_ASSIGN(c.rope_theta, get_number(*rope, "rope_theta"));
    double partial = 1.0;
    if (const json::Value* p = rope->find("partial_rotary_factor"); p != nullptr) {
        if (!p->is_number() || !(p->as_number() > 0.0) || p->as_number() > 1.0) {
            return missing("rope_parameters.partial_rotary_factor");
        }
        partial = p->as_number();
    }
    const double rot = static_cast<double>(c.head_dim) * partial;
    c.rotary_dim = static_cast<std::int64_t>(rot);
    if (static_cast<double>(c.rotary_dim) != rot || c.rotary_dim % 2 != 0) {
        return err("config.json: head_dim * partial_rotary_factor must be an even integer");
    }

    // Settings this engine assumes. Fail now rather than compute nonsense later.
    const json::Value* tied = doc.value().find("tie_word_embeddings");
    if (tied == nullptr) {
        tied = t.find("tie_word_embeddings");
    }
    if (tied == nullptr || !tied->is_bool() || !tied->as_bool()) {
        return err("config.json: only tied embeddings are supported (tie_word_embeddings)");
    }
    if (c.n_heads % c.n_kv_heads != 0) {
        return err("config.json: num_attention_heads must be a multiple of num_key_value_heads");
    }
    if (c.lin_k_heads != c.lin_v_heads) {
        return err("config.json: grouped DeltaNet value heads are not supported");
    }
    return c;
}

#undef BIBBITY_TRY_ASSIGN

Result<std::string> read_file(const std::string& path) {
    // unique_ptr with fclose as the deleter: the file closes on every return path.
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> f(std::fopen(path.c_str(), "rb"), &std::fclose);
    if (!f) {
        return err("cannot open ", path);
    }
    std::string out;
    char buf[1 << 16];
    std::size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), f.get())) > 0) {
        out.append(buf, n);
    }
    if (std::ferror(f.get())) {
        return err("error reading ", path);
    }
    return out;
}

Result<ModelConfig> load_config(const std::string& model_dir) {
    Result<std::string> text = read_file(model_dir + "/config.json");
    if (!text) {
        return Error{text.error()};
    }
    return parse_config(text.value());
}

}  // namespace bibbity
