#pragma once

// Shape checks shared by the op implementations. Internal to src/ops.

#include <cstdint>

#include "runtime/check.h"
#include "runtime/tensor.h"

namespace bibbity::ops::detail {

template <typename A, typename B>
bool same_shape(const BasicView<A>& a, const BasicView<B>& b) {
    if (a.rank() != b.rank()) {
        return false;
    }
    for (int d = 0; d < a.rank(); ++d) {
        if (a.shape(d) != b.shape(d)) {
            return false;
        }
    }
    return true;
}

// Number of rows when the last dim is the row: numel / last dim. An empty view (an empty
// slice has a 0-length dim) has 0 rows; without the check, a rank-1 empty slice is 0 / 0.
template <typename T>
std::int64_t rows_of(const BasicView<T>& v) {
    const std::int64_t n = v.numel();
    return n == 0 ? 0 : n / v.shape(v.rank() - 1);
}

// True if [a, a + na) and [b, b + nb) share any float. Compared as integers: C++ leaves `<`
// between pointers into different arrays unspecified, and these usually are different arrays.
inline bool overlaps(const float* a, std::int64_t na, const float* b, std::int64_t nb) {
    const auto pa = reinterpret_cast<std::uintptr_t>(a);
    const auto pb = reinterpret_cast<std::uintptr_t>(b);
    const auto bytes_a = static_cast<std::uintptr_t>(na) * sizeof(float);
    const auto bytes_b = static_cast<std::uintptr_t>(nb) * sizeof(float);
    return pa < pb + bytes_b && pb < pa + bytes_a;
}

// out may be the input itself (in place) or separate memory, never a shifted overlap.
inline bool same_or_disjoint(const float* in, std::int64_t n_in, const float* out,
                             std::int64_t n_out) {
    return in == out || !overlaps(in, n_in, out, n_out);
}

}  // namespace bibbity::ops::detail
