# Ops (M1)

Naive reference ops in `src/ops/ops.h`. Simple, correct, single-threaded, no SIMD. Later milestones add fast versions (M7 GEMV, M8 GEMM, M9 attention and DeltaNet) and test them against these.

## Conventions
- **Views in, views out.** Inputs are `ConstTensorView`, outputs `TensorView`. Ops never allocate and never own: the caller passes the output buffer. So the forward pass decides every allocation, and the allocation counter can prove the hot path allocates nothing.
- **Contiguous only** (checked). Strided inputs, such as one head out of a wider buffer, come later.
- **Shape mismatches abort** via `BIBBITY_CHECK`, with a message naming the op.
- **Row ops** (softmax, norms) work over the last dimension. Every other dimension counts as more rows.
- **Aliasing:**
  - Elementwise and row ops allow `out` to be the input itself (in place), because each element or row is fully read before it's written.
  - Partial overlap is rejected.
  - Ops that read an input many times per output (matvec, matmul, conv1d) reject any overlap.
- **Weight layout** is nn.Linear's `[out, in]`. `matvec(w, x)` = `w x`, and `matmul(x, w)` = `x wᵀ`. Both walk contiguous rows of `w`.

## The ops
| Op | Math | Notes |
| --- | --- | --- |
| `add`, `mul` | `a + b`, `a * b` | bit-exact vs NumPy |
| `sigmoid`, `silu` | `1/(1+e^-x)`, `x·sigmoid(x)` | branch on sign so `exp` never overflows |
| `softmax` | `exp(x - max) / Σ` | max-subtracted: finite even at x ≈ 1000 |
| `rmsnorm_1p` | `x / √(mean(x²)+ε) · (1+w)` | Qwen3.5 layer, q/k, final norms (zero-centered weights) |
| `rmsnorm` | `x / √(mean(x²)+ε) · w` | DeltaNet output norm |
| `l2norm` | `x / √(Σx² + ε)` | DeltaNet q, k; ε on the sum |
| `matvec` | `y = w x` | decode shape |
| `matmul` | `out = x wᵀ` | prefill shape; row m = `matvec(w, x[m])` bit for bit |
| `embedding` | `out[t] = table[ids[t]]` | ids range-checked always |
| `rope` | rotate-half on the first `rotary_dim` dims | in place; angle computed in double |
| `conv1d_causal` | `out[t,c] = Σ_k w[c,k]·x[t-K+1+k, c]` | depthwise, zero left padding, no activation |

## Precision
- Accumulation is float32, in order, like the reference model's fp32 path.
- RoPE angles are computed in double. HF computes them in float32. Checked at M2 (`tools/precision_study.py`): up to position 633 both give the same error vs HF (~4e-5 on logits), so double stays.

## Testing
- `tools/make_op_fixtures.py` writes `tests/unit/op_fixtures.h`. Inputs are float32; expected outputs are computed in float64 from those exact inputs, then rounded to float32. Fixed seed, byte-identical reruns.
- Tolerances are per op and documented in the tests: 0 for add, mul and embedding; a few ulps for exp/sqrt ops; growing with K for dot products.
- Property tests check what a fixture can't:
  - softmax rows sum to 1,
  - RoPE preserves each pair's length and is the identity at position 0,
  - conv1d never looks ahead,
  - matmul rows equal matvec.
