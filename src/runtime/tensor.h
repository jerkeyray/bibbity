#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <new>
#include <span>
#include <type_traits>

#include "runtime/check.h"

namespace bibbity {

inline constexpr std::size_t kAlignment = 128;  // M5 cache line (sysctl hw.cachelinesize)
inline constexpr int kMaxRank = 4;
using Dims = std::array<std::int64_t, kMaxRank>;

// Frees memory that came from ::operator new(bytes, std::align_val_t{kAlignment}).
// The aligned new must be paired with the aligned delete; mixing forms is UB.
struct AlignedDeleter {
    void operator()(float* p) const noexcept;
};

// Non-owning: pointer + shape + strides (in elements). Cheap to copy, pass by value.
// T = float (writable) or const float (read-only).
// A view never keeps its memory alive: it must not outlive the Tensor it came from.
template <typename T>
class BasicView {
  public:
    BasicView() = default;
    BasicView(T* data, int rank, const Dims& shape, const Dims& strides);

    T* data() const { return data_; }
    int rank() const { return rank_; }
    std::int64_t shape(int d) const;
    std::int64_t stride(int d) const;
    std::int64_t numel() const;
    bool is_contiguous() const;

    BasicView row(std::int64_t r) const;                          // drop dim 0
    BasicView slice(std::int64_t begin, std::int64_t end) const;  // [begin, end) on dim 0

    // A writable view converts to a read-only one (TensorView -> ConstTensorView), never
    // the other way. `requires` removes this for the const view, which would otherwise
    // declare a conversion to its own type.
    operator BasicView<const T>() const
        requires(!std::is_const_v<T>)
    {
        return BasicView<const T>(data_, rank_, shape_, strides_);
    }

  private:
    T* data_ = nullptr;
    int rank_ = 0;
    Dims shape_{};
    Dims strides_{};
};

using TensorView = BasicView<float>;
using ConstTensorView = BasicView<const float>;

// Owning, contiguous, row-major, 128-byte aligned. Move-only.
class Tensor {
  public:
    Tensor() = default;  // empty: no data, rank 0
    explicit Tensor(std::initializer_list<std::int64_t> shape);
    // Same, for a shape known only at runtime (e.g. read from a checkpoint header).
    explicit Tensor(std::span<const std::int64_t> shape);

    static Tensor zeros(std::initializer_list<std::int64_t> shape);

    ~Tensor() = default;  // data_'s AlignedDeleter frees the buffer

    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;

    Tensor(Tensor&& other) noexcept;
    Tensor& operator=(Tensor&& other) noexcept;

    Tensor clone() const;  // the only way to copy: new buffer, same values

    TensorView view();
    ConstTensorView view() const;

    bool empty() const { return data_ == nullptr; }
    float* data() { return data_.get(); }
    const float* data() const { return data_.get(); }
    int rank() const { return rank_; }
    std::int64_t shape(int d) const;
    std::int64_t stride(int d) const;
    std::int64_t numel() const { return numel_; }

  private:
    void allocate(int rank, const Dims& shape);  // set shape, strides, numel; allocate
    void reset_shape() noexcept;                 // back to the empty state's metadata

    std::unique_ptr<float[], AlignedDeleter> data_;
    int rank_ = 0;
    Dims shape_{};
    Dims strides_{};
    std::int64_t numel_ = 0;
};

// ---------------------------------------------------------------------------
// BasicView bodies. Templates live in the header: the compiler needs the body
// wherever BasicView<float> or BasicView<const float> is used.
// ---------------------------------------------------------------------------

template <typename T>
BasicView<T>::BasicView(T* data, int rank, const Dims& shape, const Dims& strides)
    : data_(data), rank_(rank), shape_(shape), strides_(strides) {
    BIBBITY_CHECK(rank >= 0 && rank <= kMaxRank, "view rank out of range");
}

template <typename T>
std::int64_t BasicView<T>::shape(int d) const {
    BIBBITY_CHECK(d >= 0 && d < rank_, "dimension out of range");
    return shape_[static_cast<std::size_t>(d)];
}

template <typename T>
std::int64_t BasicView<T>::stride(int d) const {
    BIBBITY_CHECK(d >= 0 && d < rank_, "dimension out of range");
    return strides_[static_cast<std::size_t>(d)];
}

template <typename T>
std::int64_t BasicView<T>::numel() const {
    if (rank_ == 0) {
        return 0;
    }
    std::int64_t n = 1;
    for (int d = 0; d < rank_; ++d) {
        n *= shape_[static_cast<std::size_t>(d)];
    }
    return n;
}

// Contiguous = the strides are exactly row-major for this shape, so the elements sit in
// one unbroken run of memory. Walk from the last dim: its stride must be 1, the next must
// be shape[last], and so on. A dim of size 1 is never stepped over, so its stride is free.
template <typename T>
bool BasicView<T>::is_contiguous() const {
    std::int64_t expected = 1;
    for (int d = rank_ - 1; d >= 0; --d) {
        const auto i = static_cast<std::size_t>(d);
        if (shape_[i] != 1 && strides_[i] != expected) {
            return false;
        }
        expected *= shape_[i];
    }
    return true;
}

// Row r: move the pointer r steps along dim 0, then shift the remaining dims down.
template <typename T>
BasicView<T> BasicView<T>::row(std::int64_t r) const {
    BIBBITY_CHECK(rank_ >= 1, "row() on a rank-0 view");
    BIBBITY_CHECK(r >= 0 && r < shape_[0], "row index out of range");
    Dims shape{};
    Dims strides{};
    for (int d = 1; d < rank_; ++d) {
        const auto i = static_cast<std::size_t>(d);
        shape[i - 1] = shape_[i];
        strides[i - 1] = strides_[i];
    }
    return BasicView(data_ + r * strides_[0], rank_ - 1, shape, strides);
}

// Rows [begin, end): same rank and strides, shorter dim 0. begin == end gives an empty view.
template <typename T>
BasicView<T> BasicView<T>::slice(std::int64_t begin, std::int64_t end) const {
    BIBBITY_CHECK(rank_ >= 1, "slice() on a rank-0 view");
    BIBBITY_CHECK(begin >= 0 && begin <= end && end <= shape_[0], "slice range out of bounds");
    Dims shape = shape_;
    shape[0] = end - begin;
    return BasicView(data_ + begin * strides_[0], rank_, shape, strides_);
}

}  // namespace bibbity
