#pragma once
// A 2D weight matrix [rows, cols] in either of two storage formats:
//   F32   an owned fp32 Tensor (widened at load: the M3 path, 3 GB for the model)
//   BF16  a pointer into the mmapped checkpoint: zero-copy, nothing read at load, 1.5 GB
//
// bf16 is the top 16 bits of an fp32 (same sign and exponent, 7 of 23 mantissa bits). The
// checkpoint is stored in bf16, so widening it to fp32 (a 16-bit shift) is exact: an F32
// weight and a BF16 weight of the same tensor hold the same numbers. The kernels widen bf16
// in registers and keep the fp32 kernels' summation order, so the model gives bit-identical
// results in both formats. Only the bytes read per token change: half.
//
// A BF16 Weight borrows: it must not outlive the Safetensors (the mapping) it came from.

#include <bit>
#include <cstdint>
#include <utility>

#include "runtime/check.h"
#include "runtime/tensor.h"

namespace bibbity {

enum class WeightFormat { F32, BF16 };

// bf16 matrix view: row-major, rows of `cols` elements, contiguous. Only 2-byte aligned.
struct Bf16Matrix {
    const std::uint16_t* data = nullptr;
    std::int64_t rows = 0;
    std::int64_t cols = 0;
};

class Weight {
  public:
    Weight() = default;

    static Weight f32(Tensor t) {
        BIBBITY_CHECK(t.rank() == 2, "Weight: must be 2D");
        Weight w;
        w.format_ = WeightFormat::F32;
        w.rows_ = t.shape(0);
        w.cols_ = t.shape(1);
        w.owned_ = std::move(t);
        return w;
    }

    static Weight bf16(const std::uint16_t* data, std::int64_t rows, std::int64_t cols) {
        Weight w;
        w.format_ = WeightFormat::BF16;
        w.rows_ = rows;
        w.cols_ = cols;
        w.bf16_ = data;
        return w;
    }

    WeightFormat format() const { return format_; }
    std::int64_t rows() const { return rows_; }
    std::int64_t cols() const { return cols_; }
    std::int64_t bytes() const { return rows_ * cols_ * (format_ == WeightFormat::F32 ? 4 : 2); }

    ConstTensorView f32() const {
        BIBBITY_CHECK(format_ == WeightFormat::F32, "Weight::f32() on a bf16 weight");
        return owned_.view();
    }
    Bf16Matrix bf16() const {
        BIBBITY_CHECK(format_ == WeightFormat::BF16, "Weight::bf16() on an fp32 weight");
        return {bf16_, rows_, cols_};
    }

  private:
    WeightFormat format_ = WeightFormat::F32;
    std::int64_t rows_ = 0;
    std::int64_t cols_ = 0;
    Tensor owned_;
    const std::uint16_t* bf16_ = nullptr;
};

// bf16 bits → fp32. Exact.
inline float bf16_to_float(std::uint16_t h) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(h) << 16);
}

}  // namespace bibbity
