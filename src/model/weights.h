#pragma once

// All text-model weights, converted to fp32 owned Tensors at load (M3; bf16 storage with
// zero-copy mmap comes at M10). About 3 GB. Shapes are checked against the config: a
// wrong or missing tensor is a load error naming it (FR-4). Vision and MTP weights are
// never touched (FR-3).
//
// Linear weights keep nn.Linear's [out, in] layout, the order ops::matvec/matmul expect.

#include <string>
#include <vector>

#include "loader/config.h"
#include "loader/safetensors.h"
#include "runtime/result.h"
#include "runtime/tensor.h"

namespace bibbity {

struct MlpWeights {
    Tensor gate;  // [intermediate, hidden]
    Tensor up;    // [intermediate, hidden]
    Tensor down;  // [hidden, intermediate]
};

struct AttentionWeights {
    Tensor q_proj;  // [n_heads * head_dim * 2, hidden]: per head, q then gate
    Tensor k_proj;  // [n_kv_heads * head_dim, hidden]
    Tensor v_proj;  // [n_kv_heads * head_dim, hidden]
    Tensor o_proj;  // [hidden, n_heads * head_dim]
    Tensor q_norm;  // [head_dim], (1 + w)
    Tensor k_norm;  // [head_dim], (1 + w)
};

struct DeltaNetWeights {
    Tensor in_proj_qkv;  // [2 * k_heads * k_dim + v_heads * v_dim, hidden]
    Tensor in_proj_z;    // [v_heads * v_dim, hidden]  output gate
    Tensor in_proj_a;    // [v_heads, hidden]          decay input
    Tensor in_proj_b;    // [v_heads, hidden]          beta (write strength)
    Tensor conv;         // [qkv_dim, kernel]  (stored [qkv_dim, 1, kernel])
    Tensor dt_bias;      // [v_heads]
    Tensor a_log;        // [v_heads]  (F32 in the checkpoint)
    Tensor norm;         // [v_dim]    plain w (F32 in the checkpoint)
    Tensor out_proj;     // [hidden, v_heads * v_dim]
};

struct LayerWeights {
    LayerType type = LayerType::DeltaNet;
    Tensor input_norm;  // [hidden], (1 + w)
    Tensor post_norm;   // [hidden], (1 + w)
    MlpWeights mlp;
    AttentionWeights attn;  // empty unless type == Attention
    DeltaNetWeights delta;  // empty unless type == DeltaNet
};

struct ModelWeights {
    Tensor embed;       // [vocab, hidden], also the output layer (tied)
    Tensor final_norm;  // [hidden], (1 + w)
    std::vector<LayerWeights> layers;
};

// Load every text-model weight from an opened checkpoint.
Result<ModelWeights> load_weights(const Safetensors& st, const ModelConfig& cfg);

// The single .safetensors file in model_dir.
Result<std::string> find_checkpoint(const std::string& model_dir);

}  // namespace bibbity
