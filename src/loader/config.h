#pragma once

// Model hyperparameters, read from config.json (FR-2: nothing model-specific is hardcoded).

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "runtime/result.h"

namespace bibbity {

enum class LayerType { DeltaNet, Attention };  // "linear_attention", "full_attention"

struct ModelConfig {
    std::int64_t hidden = 0;        // hidden_size (1024)
    std::int64_t intermediate = 0;  // intermediate_size, SwiGLU width (3584)
    std::int64_t vocab = 0;         // vocab_size (248320)
    float rms_eps = 0.0f;           // rms_norm_eps (1e-6)
    std::vector<LayerType> layers;  // layer_types, one per layer (24)

    // Gated full attention
    std::int64_t n_heads = 0;     // num_attention_heads (8)
    std::int64_t n_kv_heads = 0;  // num_key_value_heads (2)
    std::int64_t head_dim = 0;    // head_dim (256)
    std::int64_t rotary_dim = 0;  // head_dim * partial_rotary_factor (64)
    double rope_theta = 0.0;      // rope_parameters.rope_theta (1e7)

    // Gated DeltaNet
    std::int64_t lin_k_heads = 0;  // linear_num_key_heads (16)
    std::int64_t lin_v_heads = 0;  // linear_num_value_heads (16)
    std::int64_t lin_k_dim = 0;    // linear_key_head_dim (128)
    std::int64_t lin_v_dim = 0;    // linear_value_head_dim (128)
    std::int64_t conv_kernel = 0;  // linear_conv_kernel_dim (4)

    std::int64_t n_layers() const { return static_cast<std::int64_t>(layers.size()); }
    std::int64_t q_proj_rows() const { return n_heads * head_dim * 2; }  // q and gate, per head
    std::int64_t kv_dim() const { return n_kv_heads * head_dim; }
    std::int64_t attn_out_dim() const { return n_heads * head_dim; }
    std::int64_t lin_qkv_dim() const {
        return 2 * lin_k_heads * lin_k_dim + lin_v_heads * lin_v_dim;
    }
    std::int64_t lin_v_total() const { return lin_v_heads * lin_v_dim; }
};

// Parse config.json text. Reads the "text_config" block when present (Qwen3.5 nests the
// language model's settings there). Every key is required; a missing or wrong-typed key is
// an error naming the key. Also rejects settings this engine doesn't support (untied
// embeddings, grouped value heads, odd rotary dims).
Result<ModelConfig> parse_config(std::string_view json_text);

// Read and parse <model_dir>/config.json.
Result<ModelConfig> load_config(const std::string& model_dir);

// Read a whole file into a string (used for config.json; the weights are mmapped instead).
Result<std::string> read_file(const std::string& path);

}  // namespace bibbity
