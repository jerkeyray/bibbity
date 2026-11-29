#include "layers/layers.h"
#include "ops/ops.h"
#include "runtime/trace.h"

namespace bibbity::layers {

void ffn(const MlpWeights& w, ConstTensorView x, TensorView out, Arena& arena) {
    const std::int64_t T = x.shape(0);
    const std::int64_t H = x.shape(1);
    const std::int64_t I = w.gate.shape(0);
    const Arena::Mark mark = arena.mark();
    const TensorView gate = arena.alloc({T, I});
    const TensorView up = arena.alloc({T, I});
    {
        // Bytes: the two weight matrices dominate (2 x 3584 x 1024 x 4 B = 29 MB per layer).
        BIBBITY_TRACE("ffn.gate_up", 2 * I * H * 4 + 2 * T * I * 4);
        ops::linear(x, w.gate.view(), gate);
        ops::linear(x, w.up.view(), up);
    }
    {
        BIBBITY_TRACE("ffn.silu_mul", 3 * T * I * 4);
        ops::silu(gate, gate);
        ops::mul(gate, up, gate);
    }
    {
        BIBBITY_TRACE("ffn.down", I * H * 4 + T * (I + H) * 4);
        ops::linear(gate, w.down.view(), out);
    }
    arena.release(mark);
}

}  // namespace bibbity::layers
