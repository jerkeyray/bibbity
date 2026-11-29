#include "runtime/arena.h"

#include <algorithm>

#include "runtime/check.h"

namespace bibbity {

namespace {
// Round every allocation up to whole cache lines, so each one starts 128-byte aligned
// (the buffer itself is) and two temporaries never share a line.
constexpr std::int64_t kLineFloats = static_cast<std::int64_t>(kAlignment / sizeof(float));
}  // namespace

Arena::Arena(std::int64_t floats) : buf_({std::max<std::int64_t>(floats, kLineFloats)}) {}

TensorView Arena::alloc(std::initializer_list<std::int64_t> shape) {
    BIBBITY_CHECK(shape.size() >= 1 && shape.size() <= static_cast<std::size_t>(kMaxRank),
                  "arena: rank must be 1..4");
    Dims dims{};
    Dims strides{};
    std::int64_t n = 1;
    std::size_t i = 0;
    for (std::int64_t d : shape) {
        BIBBITY_CHECK(d > 0, "arena: every dimension must be > 0");
        dims[i++] = d;
        n *= d;
    }
    // Row-major strides, last dim first.
    std::int64_t s = 1;
    for (int d = static_cast<int>(shape.size()) - 1; d >= 0; --d) {
        strides[static_cast<std::size_t>(d)] = s;
        s *= dims[static_cast<std::size_t>(d)];
    }
    const std::int64_t rounded = (n + kLineFloats - 1) / kLineFloats * kLineFloats;
    BIBBITY_CHECK(used_ + rounded <= capacity(), "arena: out of space (size it bigger)");
    float* p = buf_.data() + used_;
    used_ += rounded;
    high_water_ = std::max(high_water_, used_);
    return TensorView(p, static_cast<int>(shape.size()), dims, strides);
}

void Arena::release(Mark m) {
    BIBBITY_CHECK(m >= 0 && m <= used_, "arena: release to a mark that isn't below the top");
    used_ = m;
}

}  // namespace bibbity
