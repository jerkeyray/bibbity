#pragma once
// A 2D weight matrix [rows, cols] in one of three storage formats:
//   W4A8  an owned packed matrix for experimental quantized inference
//   F32   an owned fp32 Tensor (widened at load, 3 GB for the model)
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
#include <memory>
#include <utility>

#include "runtime/check.h"
#include "runtime/tensor.h"

namespace bibbity {

namespace research {
class Int4Matrix;
}

enum class Int4Scale { Peak, Fitted };

enum class WeightFormat { F32, BF16, W4A8 };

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

    static Weight w4a8(Bf16Matrix src, Int4Scale mode = Int4Scale::Peak);
    const research::Int4Matrix& packed() const {
        BIBBITY_CHECK(packed_ != nullptr, "expected a W4A8 matrix");
        return *packed_;
    }

    WeightFormat format() const { return format_; }
    std::int64_t rows() const { return rows_; }
    std::int64_t cols() const { return cols_; }
    std::int64_t bytes() const {
        if (packed_) return packed_bytes_;
        return rows_ * cols_ * (format_ == WeightFormat::F32 ? 4 : 2);
    }

    ConstTensorView f32() const {
        BIBBITY_CHECK(format_ == WeightFormat::F32, "expected an fp32 weight");
        return owned_.view();
    }
    Bf16Matrix bf16() const {
        BIBBITY_CHECK(format_ == WeightFormat::BF16, "expected a bf16 weight");
        return {bf16_, rows_, cols_};
    }

  private:
    WeightFormat format_ = WeightFormat::F32;
    std::int64_t rows_ = 0;
    std::int64_t cols_ = 0;
    Tensor owned_;
    std::shared_ptr<const research::Int4Matrix> packed_;
    std::int64_t packed_bytes_ = 0;
    const std::uint16_t* bf16_ = nullptr;
};

// bf16 bits → fp32. Exact.
inline float bf16_to_float(std::uint16_t h) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(h) << 16);
}

}  // namespace bibbity
