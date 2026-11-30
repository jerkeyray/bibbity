// The fast GEMV: y = w x for one token (decode). M7, written by the user (PRD S-4).
//
// Until the fast version lands this forwards to the naive matvec, so everything that calls
// ops::linear with one token already runs through here and speeds up the moment it does.
//
// Contract (see ops.h): w [N, K], x [K], y [N], all contiguous; y overlaps neither w nor x;
// x may start at any float offset. Checked by tests/unit/ops_gemv_test.cpp against matvec,
// measured by bench/micro/gemv_bench.cpp per weight shape.

#include "ops/ops.h"

namespace bibbity::ops {

void matvec_fast(ConstTensorView w, ConstTensorView x, TensorView y) {
    matvec(w, x, y);
}

}  // namespace bibbity::ops
