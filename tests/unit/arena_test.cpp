#include "runtime/arena.h"

#include <gtest/gtest.h>

#include <cstdint>

namespace bibbity {
namespace {

bool aligned_128(const void* p) {
    return reinterpret_cast<std::uintptr_t>(p) % kAlignment == 0;
}

TEST(Arena, AllocationsAreContiguousAlignedAndDisjoint) {
    Arena a(1024);
    const TensorView x = a.alloc({3, 5});  // 15 floats -> rounds to one 32-float line
    const TensorView y = a.alloc({10});
    EXPECT_TRUE(x.is_contiguous());
    EXPECT_EQ(x.shape(0), 3);
    EXPECT_EQ(x.stride(0), 5);
    EXPECT_TRUE(aligned_128(x.data()));
    EXPECT_TRUE(aligned_128(y.data()));
    EXPECT_EQ(y.data(), x.data() + 32);  // the next cache line
    EXPECT_EQ(a.used(), 64);
}

TEST(Arena, ReleaseReusesTheSpace) {
    Arena a(1024);
    a.alloc({8});
    const Arena::Mark m = a.mark();
    const float* first = a.alloc({100}).data();
    a.release(m);
    EXPECT_EQ(a.alloc({100}).data(), first);  // same memory again
    EXPECT_EQ(a.high_water(), a.used());
    a.reset();
    EXPECT_EQ(a.used(), 0);
    EXPECT_GT(a.high_water(), 0);  // the peak is remembered
}

TEST(ArenaDeathTest, OverflowAndBadReleaseAbort) {
    Arena a(64);
    EXPECT_DEATH(a.alloc({65}), "out of space");
    a.alloc({8});
    EXPECT_DEATH(a.release(1000), "release");
    EXPECT_DEATH(a.alloc({0}), "> 0");
}

}  // namespace
}  // namespace bibbity
