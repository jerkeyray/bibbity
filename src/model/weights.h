#pragma once

// All text-model weights. The 2D matrices (every projection and the embedding) are Weights:
// by default bf16, borrowed zero-copy from the mmapped checkpoint (1.5 GB, nothing copied at
// load), or with WeightFormat::F32 widened to owned fp32 Tensors (3 GB, the M3 path). Both
// give bit-identical results (runtime/weight.h). The small vectors (norms, conv, decay
// params) are always fp32 Tensors. A bf16 ModelWeights must not outlive its Safetensors. Shapes are checked against the config: a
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
#include "runtime/weight.h"

namespace bibbity {

struct MlpWeights {
    Weight gate;  // [intermediate, hidden]
    Weight up;    // [intermediate, hidden]
    Weight down;  // [hidden, intermediate]
};

struct AttentionWeights {
    Weight q_proj;  // [n_heads * head_dim * 2, hidden]: per head, q then gate
    Weight k_proj;  // [n_kv_heads * head_dim, hidden]
    Weight v_proj;  // [n_kv_heads * head_dim, hidden]
    Weight o_proj;  // [hidden, n_heads * head_dim]
    Tensor q_norm;  // [head_dim], (1 + w)
    Tensor k_norm;  // [head_dim], (1 + w)
};

struct DeltaNetWeights {
    Weight in_proj_qkv;  // [2 * k_heads * k_dim + v_heads * v_dim, hidden]
    Weight in_proj_z;    // [v_heads * v_dim, hidden]  output gate
    Weight in_proj_a;    // [v_heads, hidden]          decay input
    Weight in_proj_b;    // [v_heads, hidden]          beta (write strength)
    Tensor conv;         // [qkv_dim, kernel]  (stored [qkv_dim, 1, kernel])
    Tensor dt_bias;      // [v_heads]
    Tensor a_log;        // [v_heads]  (F32 in the checkpoint)
    Tensor norm;         // [v_dim]    plain w (F32 in the checkpoint)
    Weight out_proj;     // [hidden, v_heads * v_dim]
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
    Weight embed;       // [vocab, hidden], also the output layer (tied)
    Tensor final_norm;  // [hidden], (1 + w)
    std::vector<LayerWeights> layers;
};

// Load every text-model weight from an opened checkpoint.
Result<ModelWeights> load_weights(const Safetensors& st, const ModelConfig& cfg,
                                  WeightFormat format = WeightFormat::BF16);

// The single .safetensors file in model_dir.
Result<std::string> find_checkpoint(const std::string& model_dir);

}  // namespace bibbity
