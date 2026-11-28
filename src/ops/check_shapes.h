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

// Number of rows when the last dim is the row: numel / last dim.
template <typename T>
std::int64_t rows_of(const BasicView<T>& v) {
    return v.numel() / v.shape(v.rank() - 1);
}

// True if [a, a + na) and [b, b + nb) share any float.
inline bool overlaps(const float* a, std::int64_t na, const float* b, std::int64_t nb) {
    return a < b + nb && b < a + na;
}

}  // namespace bibbity::ops::detail
