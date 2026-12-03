#pragma once

// Naive reference ops (M1): simple, correct, single-threaded, no SIMD. Later milestones
// add fast versions and test them against these.
//
// Conventions for every op:
//   - Inputs are ConstTensorView, outputs TensorView. Ops never allocate and never own:
//     the caller provides the output buffer (a Tensor's view, or a slice of one).
//   - Inputs and outputs must be contiguous (checked). Strided views come later.
//   - Shape mismatches abort with BIBBITY_CHECK.
//   - "Row" ops (softmax, norms) work over the last dimension; every other dimension is
//     treated as a batch of rows.
//   - Aliasing: elementwise and row ops allow out to be the same memory as an input
//     (in place). Ops that read an input more than once per output (matvec, matmul, conv1d)
//     require out not to overlap any input.

#include <cstdint>
#include <span>

#include "runtime/tensor.h"
#include "runtime/weight.h"

namespace bibbity::ops {

// ---- Elementwise: out and inputs have the same shape ----

void add(ConstTensorView a, ConstTensorView b, TensorView out);  // out = a + b
void mul(ConstTensorView a, ConstTensorView b, TensorView out);  // out = a * b
void sigmoid(ConstTensorView x, TensorView out);                 // 1 / (1 + e^-x)
void silu(ConstTensorView x, TensorView out);                    // x * sigmoid(x)

// ---- Row ops: each row of the last dimension is processed on its own ----
// out has x's shape. out may be x itself, but must not partly overlap it.

// exp(x - max) / sum(exp(x - max)). Subtracting the row max first keeps exp() <= 1, so it
// can't overflow; the result is mathematically identical.
void softmax(ConstTensorView x, TensorView out);

// x / sqrt(mean(x^2) + eps) * (1 + w). Qwen3.5's layer norms, q/k norms and final norm:
// the weights are stored zero-centered, so 1 + w is the real scale. w: [last dim].
void rmsnorm_1p(ConstTensorView x, ConstTensorView w, float eps, TensorView out);

// x / sqrt(mean(x^2) + eps) * w. Plain weight: the DeltaNet output norm.
void rmsnorm(ConstTensorView x, ConstTensorView w, float eps, TensorView out);

// x / sqrt(sum(x^2) + eps). DeltaNet q and k. Note eps is added to the sum, not the mean.
void l2norm(ConstTensorView x, float eps, TensorView out);

// ---- Matrix ops. Weights use nn.Linear's layout: w is [out, in] = [N, K] ----
// out must not overlap any input.

// y = w x. w [N, K], x [K], y [N]. One dot product per output: walks w row by row, which
// is the order w sits in memory. Decode (one token) is this op.
void matvec(ConstTensorView w, ConstTensorView x, TensorView y);

// out = x wᵀ. x [M, K] (M tokens), w [N, K], out [M, N]. Every linear layer in the model.
// Row m of out is matvec(w, x[m]). Prefill (many tokens) is this op.
void matmul(ConstTensorView x, ConstTensorView w, TensorView out);

// The fast GEMV (M7, written by the user; src/ops/gemv.cpp). Same contract as matvec:
// w [N, K], x [K], y [N], contiguous, y not overlapping w or x. x may start at any float
// offset (it's often a row of a bigger tensor), so don't assume x is 16-byte aligned.
// Results may differ from matvec by summation order only (CR-2): tests/unit/ops_gemv_test.cpp
// checks it against matvec, and bench/micro/gemv_bench.cpp measures it per weight shape.
void matvec_fast(ConstTensorView w, ConstTensorView x, TensorView y);

// The prefill matmul (src/ops/gemm.cpp): same contract as matmul, computed by Accelerate's
// cblas_sgemm as a stand-in until a research question needs our own GEMM (M8, parked).
// Differs from matmul by summation order (CR-2), possibly depending on M; checked by
// tests/unit/ops_gemm_test.cpp.
void matmul_fast(ConstTensorView x, ConstTensorView w, TensorView out);

// bf16 weights, same contracts as matvec_fast / matmul_fast. The weights widen exactly to
// fp32 and the kernels keep the fp32 summation order, so results equal the fp32 kernels' on
// the widened weights bit for bit (tests/unit/ops_bf16_test.cpp). Half the bytes read.
void matvec_bf16(Bf16Matrix w, ConstTensorView x, TensorView y);
void matmul_bf16(ConstTensorView x, Bf16Matrix w, TensorView out);

// out = x wᵀ for x [T, K], dispatched by shape: T == 1 (decode) → matvec_fast, T > 1
// (prefill) → matmul_fast. Every linear layer goes through here. The two sum in different
// orders, so one token through matvec_fast and the same token inside a prefill don't give
// bit-identical results. (Prefills split into different chunk sizes still do, as long as
// matmul_fast's per-row order doesn't depend on M: true for Accelerate.)
void linear(ConstTensorView x, ConstTensorView w, TensorView out);
// The same for a Weight in either format: dispatches on format and T.
void linear(ConstTensorView x, const Weight& w, TensorView out);

// ---- Model-specific ----

// out[t] = table[ids[t]]. table [V, H], out [T, H] with T = ids.size(). A row copy, no math.
// Every id must be in [0, V).
void embedding(ConstTensorView table, std::span<const std::int32_t> ids, TensorView out);
// The same for a Weight table in either format (bf16 rows are widened, exactly).
void embedding(const Weight& table, std::span<const std::int32_t> ids, TensorView out);

// Rotary position embedding, in place, on x [T, heads, head_dim]. Only the first
// `rotary_dim` dims of each head rotate (Qwen3.5: 64 of 256); the rest pass through.
// Pairing is rotate-half: dim i pairs with i + rotary_dim/2 (not i with i+1). Pair i at
// position p turns by angle p * theta^(-2i / rotary_dim). positions has T entries.
void rope(TensorView x, std::span<const std::int64_t> positions, std::int64_t rotary_dim,
          double theta);

// Causal depthwise conv1d. x [T, C], w [C, K], out [T, C]:
//   out[t, c] = sum_k w[c, k] * x[t - (K-1) + k, c], with x = 0 before t = 0.
// Depthwise: each channel has its own K-tap filter, channels never mix. Causal: output t
// sees only inputs t-K+1..t. No bias, no activation (the model applies silu after).
// out must not overlap x.
void conv1d_causal(ConstTensorView x, ConstTensorView w, TensorView out);

}  // namespace bibbity::ops
