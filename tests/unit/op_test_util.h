#pragma once

// Helpers for op tests: build tensors from fixture arrays and compare outputs.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iterator>

#include "runtime/tensor.h"

namespace bibbity::test {

// A tensor of `shape` filled from a fixture array. Checks the array has exactly numel values.
template <std::size_t N>
Tensor from_array(const float (&values)[N], std::initializer_list<std::int64_t> shape) {
    Tensor t(shape);
    EXPECT_EQ(t.numel(), static_cast<std::int64_t>(N)) << "fixture size doesn't match shape";
    std::copy_n(values, std::min<std::int64_t>(t.numel(), static_cast<std::int64_t>(N)), t.data());
    return t;
}

// Every element must satisfy |got - want| <= atol + rtol * |want|, the same rule as
// numpy.allclose. Reports how many failed, the first few, and the worst error.
template <std::size_t N>
::testing::AssertionResult all_close(ConstTensorView got, const float (&want)[N], float atol,
                                     float rtol) {
    if (got.numel() != static_cast<std::int64_t>(N)) {
        return ::testing::AssertionFailure() << "size " << got.numel() << " vs expected " << N;
    }
    const float* g = got.data();
    std::int64_t bad = 0;
    double worst = 0.0;
    ::testing::Message first;
    for (std::size_t i = 0; i < N; ++i) {
        const double err = std::fabs(static_cast<double>(g[i]) - static_cast<double>(want[i]));
        const double tol = atol + rtol * std::fabs(static_cast<double>(want[i]));
        worst = std::max(worst, err);
        if (!(err <= tol)) {  // written this way so NaN counts as a failure
            if (bad < 5) {
                first << "\n  [" << i << "] got " << g[i] << ", want " << want[i] << ", err "
                      << err;
            }
            ++bad;
        }
    }
    if (bad == 0) {
        return ::testing::AssertionSuccess();
    }
    return ::testing::AssertionFailure()
           << bad << " of " << N << " elements outside atol " << atol << " + rtol " << rtol
           << " (worst err " << worst << ")" << first;
}

}  // namespace bibbity::test
