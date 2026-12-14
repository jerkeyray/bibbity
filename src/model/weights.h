#pragma once

// All text-model weights. The 2D matrices (every projection and the embedding) are Weights:
// by default bf16, borrowed zero-copy from the mmapped checkpoint (1.5 GB, nothing copied at
// load), or with WeightFormat::F32 widened to owned fp32 Tensors (3 GB). Both give
// bit-identical results (runtime/weight.h). The small vectors (norms, conv, decay params)
// are always fp32 Tensors. A bf16 ModelWeights must not outlive its Safetensors.
//
// Shapes are checked against the config: a wrong or missing tensor is a load error naming
// it. Vision weights are never touched; the MTP block loads when the checkpoint has one.
//
// W4A8 packs main-model matrices at load. Embedding and output share that
// packed table. Tiny DeltaNet control projections and MTP weights borrow BF16,
// so the mapping must stay alive. Results differ from the two float formats.
//
// Linear weights keep nn.Linear's [out, in] layout, the order ops::matvec/matmul expect.

#include <optional>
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

// The multi-token-prediction (MTP) block: one extra gated-attention layer, trained with the
// model to predict the token after next from the final-norm hidden state at a position and
// the embedding of the token that follows it. Used as a draft model. It shares the embedding,
// and so the output layer, with the main model.
struct MtpWeights {
    Tensor norm_embed;   // [hidden], (1 + w), on the next token's embedding
    Tensor norm_hidden;  // [hidden], (1 + w), on the main model's hidden state
    Weight fc;           // [hidden, 2 * hidden]: its input is [normed embedding | normed hidden]
    LayerWeights layer;  // type Attention
    Tensor final_norm;   // [hidden], (1 + w)
};

struct ModelWeights {
    Weight embed;       // [vocab, hidden], also the output layer (tied)
    Tensor final_norm;  // [hidden], (1 + w)
    std::vector<LayerWeights> layers;
    std::optional<MtpWeights> mtp;  // when the checkpoint has an MTP block
};

// Load every text-model weight from an opened checkpoint.
Result<ModelWeights> load_weights(const Safetensors& st, const ModelConfig& cfg,
                                  WeightFormat format = WeightFormat::BF16,
                                  Int4Scale scale = Int4Scale::Peak);

// The single .safetensors file in model_dir.
Result<std::string> find_checkpoint(const std::string& model_dir);

}  // namespace bibbity
