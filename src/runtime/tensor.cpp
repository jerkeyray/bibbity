#include "runtime/tensor.h"

#include <algorithm>
#include <limits>
#include <utility>

namespace bibbity {

void AlignedDeleter::operator()(float* p) const noexcept {
    ::operator delete(p, std::align_val_t{kAlignment});
}

Tensor::Tensor(std::initializer_list<std::int64_t> shape) {
    BIBBITY_CHECK(shape.size() >= 1 && shape.size() <= static_cast<std::size_t>(kMaxRank),
                  "tensor rank must be 1..4");
    Dims dims{};
    std::copy(shape.begin(), shape.end(), dims.begin());
    allocate(static_cast<int>(shape.size()), dims);
}

Tensor::Tensor(std::span<const std::int64_t> shape) {
    BIBBITY_CHECK(shape.size() >= 1 && shape.size() <= static_cast<std::size_t>(kMaxRank),
                  "tensor rank must be 1..4");
    Dims dims{};
    std::copy(shape.begin(), shape.end(), dims.begin());
    allocate(static_cast<int>(shape.size()), dims);
}

Tensor Tensor::zeros(std::initializer_list<std::int64_t> shape) {
    Tensor t(shape);
    std::fill_n(t.data(), t.numel(), 0.0f);
    return t;  // moved out (or the move is skipped entirely): no copy, no second buffer
}

void Tensor::allocate(int rank, const Dims& shape) {
    rank_ = rank;
    shape_ = shape;

    // The byte count below is numel * 4, then rounded up by up to 127. Cap numel so neither
    // step can overflow; otherwise a huge shape would wrap to a tiny allocation.
    // (2^64 - 1 - 128) / 4 is about 2^62, which also fits in int64.
    constexpr std::int64_t kMaxNumel = static_cast<std::int64_t>(
        (std::numeric_limits<std::size_t>::max() - kAlignment) / sizeof(float));

    // Row-major strides, last dim first: stride[last] = 1, stride[d] = stride[d+1] * shape[d+1].
    std::int64_t n = 1;
    for (int d = rank - 1; d >= 0; --d) {
        const auto i = static_cast<std::size_t>(d);
        BIBBITY_CHECK(shape[i] > 0, "every dimension must be > 0");
        BIBBITY_CHECK(n <= kMaxNumel / shape[i], "tensor too large");
        strides_[i] = n;
        n *= shape[i];
    }
    numel_ = n;

    // Round the size up to a whole number of cache lines, so the next allocation never
    // shares this buffer's last line.
    const std::size_t bytes = static_cast<std::size_t>(numel_) * sizeof(float);
    const std::size_t rounded = (bytes + kAlignment - 1) / kAlignment * kAlignment;

    // Plain `new float[n]` only promises 16-byte alignment. The align_val_t overload
    // returns memory aligned to 128, and has to be freed by the matching delete.
    void* raw = ::operator new(rounded, std::align_val_t{kAlignment});
    data_.reset(static_cast<float*>(raw));
}

void Tensor::reset_shape() noexcept {
    rank_ = 0;
    shape_ = {};
    strides_ = {};
    numel_ = 0;
}

// Take other's buffer and metadata, then leave other empty. Without reset_shape(),
// other would have a null pointer but still claim a shape: numel() would lie.
Tensor::Tensor(Tensor&& other) noexcept
    : data_(std::move(other.data_)),
      rank_(other.rank_),
      shape_(other.shape_),
      strides_(other.strides_),
      numel_(other.numel_) {
    other.reset_shape();
}

// Like the move constructor, but this tensor may already own a buffer. Assigning to
// data_ hands the old pointer to the deleter, so it's freed here, not leaked.
// The self-check: t = std::move(t) would otherwise free t's buffer, then empty t.
Tensor& Tensor::operator=(Tensor&& other) noexcept {
    if (this != &other) {
        data_ = std::move(other.data_);
        rank_ = other.rank_;
        shape_ = other.shape_;
        strides_ = other.strides_;
        numel_ = other.numel_;
        other.reset_shape();
    }
    return *this;
}

Tensor Tensor::clone() const {
    Tensor out;
    if (empty()) {
        return out;
    }
    out.allocate(rank_, shape_);
    std::copy_n(data(), numel_, out.data());
    return out;
}

TensorView Tensor::view() {
    return TensorView(data_.get(), rank_, shape_, strides_);
}

ConstTensorView Tensor::view() const {
    return ConstTensorView(data_.get(), rank_, shape_, strides_);
}

std::int64_t Tensor::shape(int d) const {
    BIBBITY_CHECK(d >= 0 && d < rank_, "dimension out of range");
    return shape_[static_cast<std::size_t>(d)];
}

std::int64_t Tensor::stride(int d) const {
    BIBBITY_CHECK(d >= 0 && d < rank_, "dimension out of range");
    return strides_[static_cast<std::size_t>(d)];
}

}  // namespace bibbity
