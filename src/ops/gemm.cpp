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
#include <vector>

#include "ops/check_shapes.h"
#include "ops/ops.h"

namespace bibbity::ops {

namespace {

// Rows of w per sgemm call: a block of w (as fp32) is ~4 MiB, so the bf16 path's widened
// scratch stays in the 16 MiB L2. Depends on K only, so fp32 and bf16 make the same calls.
std::int64_t gemm_block_rows(std::int64_t k) {
    constexpr std::int64_t kBlockFloats = std::int64_t{1} << 20;
    return std::max<std::int64_t>(16, kBlockFloats / k);
}

// out[:, r0 : r0 + rows] = x · wbᵀ, where wb is `rows` fp32 rows of length K. A block of w's
// rows is a block of out's columns, so sgemm writes straight into out with ldc = N.
void sgemm_rows(ConstTensorView x, const float* wb, std::int64_t rows, TensorView out,
                std::int64_t r0) {
    const auto m = static_cast<int>(x.shape(0));
    const auto k = static_cast<int>(x.shape(1));
    const auto n = static_cast<int>(out.shape(1));
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, static_cast<int>(rows), k, 1.0f,
                x.data(), k, wb, k, 0.0f, out.data() + r0, n);
}

}  // namespace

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

    // In the same blocks of w's rows as matmul_bf16, so the two run identical sgemm calls and
    // give bit-identical results: Accelerate's summation order depends on N (measured
    // 2026-12-03: a 3-row last block summed differently from the same rows inside a full one).
    const std::int64_t block = gemm_block_rows(k);
    for (std::int64_t r0 = 0; r0 < n; r0 += block) {
        const std::int64_t rows = std::min(block, n - r0);
        sgemm_rows(x, w.data() + r0 * k, rows, out, r0);
    }
}

// bf16 weights: CBLAS has no bf16 GEMM, so widen w to fp32 a block of rows at a time into a
// scratch buffer that stays in L2, and run sgemm on each block: the same calls matmul_fast
// makes, on the same (exactly widened) numbers, so the results are bit-identical.
//
// The scratch is a function-local buffer that grows once; prefill (the only caller with
// T > 1) runs on one thread. Decode never comes here, so its zero-allocation rule holds.
void matmul_bf16(ConstTensorView x, Bf16Matrix w, TensorView out) {
    BIBBITY_CHECK(x.rank() == 2 && out.rank() == 2, "matmul_bf16: x [M, K], out [M, N]");
    BIBBITY_CHECK(x.is_contiguous() && out.is_contiguous(), "matmul_bf16 needs contiguous views");
    const std::int64_t m = x.shape(0);
    const std::int64_t k = x.shape(1);
    const std::int64_t n = w.rows;
    BIBBITY_CHECK(w.cols == k, "matmul_bf16: x and w must have the same K (columns)");
    BIBBITY_CHECK(out.shape(0) == m && out.shape(1) == n, "matmul_bf16: out must be [M, N]");
    BIBBITY_CHECK(m <= INT_MAX && n <= INT_MAX && k <= INT_MAX,
                  "matmul_bf16: dimensions must fit CBLAS's int");
    BIBBITY_CHECK(!detail::overlaps(x.data(), x.numel(), out.data(), out.numel()),
                  "matmul_bf16: out must not overlap x");
    if (m == 0 || n == 0) return;
    if (k == 0) {
        std::fill_n(out.data(), m * n, 0.0f);
        return;
    }

    const std::int64_t block = gemm_block_rows(k);
    static std::vector<float> scratch;
    const auto need = static_cast<std::size_t>(std::min(block, n) * k);
    if (scratch.size() < need) scratch.resize(need);

    for (std::int64_t r0 = 0; r0 < n; r0 += block) {
        const std::int64_t rows = std::min(block, n - r0);
        const std::uint16_t* src = w.data + r0 * k;
        for (std::int64_t i = 0; i < rows * k; ++i) {
            scratch[static_cast<std::size_t>(i)] = bf16_to_float(src[i]);
        }
        sgemm_rows(x, scratch.data(), rows, out, r0);
    }
}

}  // namespace bibbity::ops
