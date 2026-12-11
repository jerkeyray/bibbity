// Prefill matmul: out = x wᵀ for many tokens, through Accelerate's cblas_sgemm. The naive
// matmul runs prefill at ~5 tok/s; this runs it at ~250.
//
// - Weights are [out, in] = [N, K] row-major, so x wᵀ is CblasNoTrans for x and CblasTrans
//   for w. sgemm reads wᵀ in place, no copy.
// - Accelerate blocks K and uses the SME units, so results differ from matmul in the last
//   bits. Tests compare within an fp32 tolerance.
// - CBLAS takes int dimensions; checked.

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

template <typename WeightBlock>
void gemm_row_blocks(ConstTensorView x, TensorView out, WeightBlock weight_block) {
    const std::int64_t k = x.shape(1);
    const std::int64_t n = out.shape(1);
    const std::int64_t block = gemm_block_rows(k);
    const auto multiply = [&](ConstTensorView input, TensorView output) {
        for (std::int64_t r0 = 0; r0 < n; r0 += block) {
            const std::int64_t rows = std::min(block, n - r0);
            sgemm_rows(input, weight_block(r0, rows), rows, output, r0);
        }
    };
    if (x.shape(0) > 1) {
        multiply(x, out);
        return;
    }

    // Accelerate reduces a single row in a different order. For the model's projection
    // sizes, a zero second row selects the same arithmetic as larger chunks.
    static thread_local std::vector<float> scratch;
    const auto need = static_cast<std::size_t>(2 * (k + n));
    if (scratch.size() < need) scratch.resize(need);
    float* const input = scratch.data();
    float* const output = input + 2 * k;
    std::copy_n(x.data(), k, input);
    std::fill_n(input + k, k, 0.0f);
    multiply(ConstTensorView(input, 2, Dims{2, k}, Dims{k, 1}),
             TensorView(output, 2, Dims{2, n}, Dims{n, 1}));
    std::copy_n(output, n, out.data());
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

    // Same blocks of w's rows as matmul_bf16, so both make identical sgemm calls and give
    // identical results. Accelerate's summation order depends on N: a 3-row last block sums
    // differently from the same rows inside a bigger call.
    gemm_row_blocks(x, out, [&](std::int64_t r0, std::int64_t) { return w.data() + r0 * k; });
}

// bf16 weights: CBLAS has no bf16 GEMM, so widen w to fp32 a block of rows at a time into a
// scratch buffer that stays in L2, and run sgemm on each block: the same calls matmul_fast
// makes, on the same (exactly widened) numbers, so the results are bit-identical.
//
// Each thread reuses its widening buffer across calls. Decode stays on the bf16 GEMV.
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
    static thread_local std::vector<float> scratch;
    const auto need = static_cast<std::size_t>(std::min(block, n) * k);
    if (scratch.size() < need) scratch.resize(need);

    gemm_row_blocks(x, out, [&](std::int64_t r0, std::int64_t rows) {
        const std::uint16_t* src = w.data + r0 * k;
        for (std::int64_t i = 0; i < rows * k; ++i) {
            scratch[static_cast<std::size_t>(i)] = bf16_to_float(src[i]);
        }
        return scratch.data();
    });
}

}  // namespace bibbity::ops
