#include "layers/layers.h"
#include "ops/ops.h"

namespace bibbity::layers {

void ffn(const MlpWeights& w, ConstTensorView x, TensorView out) {
    const std::int64_t tokens = x.shape(0);
    const std::int64_t inter = w.gate.shape(0);
    Tensor gate({tokens, inter});
    Tensor up({tokens, inter});
    ops::matmul(x, w.gate.view(), gate.view());  // [T, 3584]
    ops::matmul(x, w.up.view(), up.view());      // [T, 3584]
    ops::silu(gate.view(), gate.view());         // in place
    ops::mul(gate.view(), up.view(), gate.view());
    ops::matmul(gate.view(), w.down.view(), out);  // [T, 1024]
}

}  // namespace bibbity::layers
