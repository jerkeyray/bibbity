// Prefill matmul: out = x wᵀ for many tokens, through Accelerate's cblas_sgemm.
//
// A stand-in, not a kernel (plan.md §0, Phase A2). The research phases run prefill thousands
// of times and the naive matmul does 4.8 tok/s, so prefill calls Apple's library until a
// research question needs our own GEMM (M8, parked; the user's if it comes back, and it
// replaces this body the way matvec_fast replaces matvec).
//
// Gotchas:
//   - Layout. Weights are [out, in] = [N, K], row-major, so x wᵀ is "x times w transposed":
//     CblasRowMajor, x NoTrans, w Trans. No copy or repack: sgemm reads wᵀ in place.
//   - Summation order. Accelerate blocks K and may use the SME units, so results differ
//     from matmul in the last bits (CR-2), and may depend on M. Tests compare within an
//     fp32 tolerance, never bit for bit.
//   - Threads. Accelerate may run on several cores by itself. That's fine for a stand-in,
//     but it isn't our thread pool, and timings include whatever it decided.
//   - int. CBLAS takes int dimensions; our shapes are far below 2^31 but it's checked.

// The new CBLAS headers (the old declarations are deprecated since macOS 13.3).
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <climits>
#include <cstdint>

#include "ops/check_shapes.h"
#include "ops/ops.h"

namespace bibbity::ops {

void matmul_fast(ConstTensorView x, ConstTensorView w, TensorView out) {
    BIBBITY_CHECK(x.rank() == 2 && w.rank() == 2 && out.rank() == 2,
                  "matmul_fast: x must be [M, K], w [N, K], out [M, N]");
    BIBBITY_CHECK(x.is_contiguous() && w.is_contiguous() && out.is_contiguous(),
                  "matmul_fast needs contiguous views");
    const std::int64_t m = x.shape(0);
    const std::int64_t k = x.shape(1);
    const std::int64_t n = w.shape(0);
    BIBBITY_CHECK(w.shape(1) == k, "matmul_fast: x and w must have the same K (columns)");
    BIBBITY_CHECK(out.shape(0) == m && out.shape(1) == n, "matmul_fast: out must be [M, N]");
    BIBBITY_CHECK(m <= INT_MAX && n <= INT_MAX && k <= INT_MAX,
                  "matmul_fast: dimensions must fit CBLAS's int");
    BIBBITY_CHECK(!detail::overlaps(x.data(), x.numel(), out.data(), out.numel()),
                  "matmul_fast: out must not overlap x");
    BIBBITY_CHECK(!detail::overlaps(w.data(), w.numel(), out.data(), out.numel()),
                  "matmul_fast: out must not overlap w");
    if (m == 0 || n == 0) return;
    if (k == 0) {  // an empty sum; CBLAS rejects a leading dimension of 0
        std::fill_n(out.data(), m * n, 0.0f);
        return;
    }

    const int M = static_cast<int>(m);
    const int N = static_cast<int>(n);
    const int K = static_cast<int>(k);
    // out[M, N] = 1 · x[M, K] · (w[N, K])ᵀ + 0 · out. Leading dimensions are row lengths.
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.0f, x.data(), K, w.data(),
                K, 0.0f, out.data(), N);
}

}  // namespace bibbity::ops
