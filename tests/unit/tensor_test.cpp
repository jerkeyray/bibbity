#include "runtime/tensor.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <type_traits>
#include <utility>

namespace bibbity {
namespace {

// The rules from docs/design/tensor.md, checked at compile time.
static_assert(!std::is_copy_constructible_v<Tensor>, "copies must not compile");
static_assert(!std::is_copy_assignable_v<Tensor>, "copies must not compile");
static_assert(std::is_nothrow_move_constructible_v<Tensor>, "vector<Tensor> needs noexcept move");
static_assert(std::is_nothrow_move_assignable_v<Tensor>);
static_assert(std::is_trivially_copyable_v<TensorView>, "views are cheap values");
static_assert(std::is_convertible_v<TensorView, ConstTensorView>, "writable -> read-only");
static_assert(!std::is_convertible_v<ConstTensorView, TensorView>, "never read-only -> writable");

bool aligned_128(const void* p) {
    return reinterpret_cast<std::uintptr_t>(p) % kAlignment == 0;
}

TEST(Tensor, ShapeStridesNumel) {
    const Tensor t({2, 3, 4});
    EXPECT_EQ(t.rank(), 3);
    EXPECT_EQ(t.shape(0), 2);
    EXPECT_EQ(t.shape(1), 3);
    EXPECT_EQ(t.shape(2), 4);
    EXPECT_EQ(t.stride(0), 12);
    EXPECT_EQ(t.stride(1), 4);
    EXPECT_EQ(t.stride(2), 1);
    EXPECT_EQ(t.numel(), 24);
    EXPECT_FALSE(t.empty());
}

TEST(Tensor, DefaultIsEmpty) {
    const Tensor t;
    EXPECT_TRUE(t.empty());
    EXPECT_EQ(t.rank(), 0);
    EXPECT_EQ(t.numel(), 0);
}

TEST(Tensor, AlignedTo128) {
    for (std::int64_t n : {1, 3, 31, 32, 33, 1000, 4096}) {
        const Tensor t({n});
        EXPECT_TRUE(aligned_128(t.data())) << "n = " << n;
    }
}

TEST(Tensor, WriteThenRead) {
    Tensor t({3, 4});
    for (std::int64_t i = 0; i < t.numel(); ++i) {
        t.data()[i] = static_cast<float>(i);
    }
    const float* p = t.data();
    EXPECT_EQ(p[0], 0.0f);
    EXPECT_EQ(p[1 * t.stride(0) + 2], 6.0f);  // element (1, 2)
    EXPECT_EQ(p[11], 11.0f);
}

TEST(Tensor, Zeros) {
    const Tensor t = Tensor::zeros({5, 7});
    for (std::int64_t i = 0; i < t.numel(); ++i) {
        EXPECT_EQ(t.data()[i], 0.0f);
    }
}

TEST(Tensor, MoveConstructTakesBufferAndEmptiesSource) {
    Tensor a({4, 4});
    const float* buf = a.data();
    Tensor b(std::move(a));
    EXPECT_EQ(b.data(), buf);  // same buffer: nothing was copied
    EXPECT_EQ(b.numel(), 16);
    EXPECT_TRUE(a.empty());  // NOLINT(bugprone-use-after-move): checking the moved-from state
    EXPECT_EQ(a.numel(), 0);
    EXPECT_EQ(a.rank(), 0);
}

TEST(Tensor, MoveAssignReplacesOldBuffer) {
    Tensor a({8});
    Tensor b({2, 2});  // b's own buffer must be freed by the assignment (ASan would flag misuse)
    const float* buf = a.data();
    b = std::move(a);
    EXPECT_EQ(b.data(), buf);
    EXPECT_EQ(b.rank(), 1);
    EXPECT_EQ(b.numel(), 8);
    EXPECT_TRUE(a.empty());  // NOLINT(bugprone-use-after-move)
}

TEST(Tensor, SelfMoveAssignKeepsData) {
    Tensor t({3});
    t.data()[0] = 42.0f;
    Tensor& alias = t;  // through an alias, so the compiler doesn't warn about self-move
    t = std::move(alias);
    ASSERT_FALSE(t.empty());
    EXPECT_EQ(t.data()[0], 42.0f);
}

TEST(Tensor, CloneIsDeepCopy) {
    Tensor a({2, 3});
    for (std::int64_t i = 0; i < a.numel(); ++i) {
        a.data()[i] = static_cast<float>(i) * 0.5f;
    }
    Tensor b = a.clone();
    EXPECT_NE(b.data(), a.data());
    EXPECT_EQ(b.rank(), a.rank());
    EXPECT_EQ(b.shape(1), 3);
    for (std::int64_t i = 0; i < a.numel(); ++i) {
        EXPECT_EQ(b.data()[i], a.data()[i]);
    }
    b.data()[0] = 99.0f;  // writing the clone leaves the original alone
    EXPECT_EQ(a.data()[0], 0.0f);
}

TEST(TensorView, WholeViewMatchesTensor) {
    Tensor t({3, 4});
    const TensorView v = t.view();
    EXPECT_EQ(v.data(), t.data());
    EXPECT_EQ(v.rank(), 2);
    EXPECT_EQ(v.numel(), 12);
    EXPECT_TRUE(v.is_contiguous());
}

TEST(TensorView, RowDropsFirstDim) {
    Tensor t({3, 4});
    const TensorView r = t.view().row(1);
    EXPECT_EQ(r.data(), t.data() + 4);
    EXPECT_EQ(r.rank(), 1);
    EXPECT_EQ(r.shape(0), 4);
    EXPECT_EQ(r.stride(0), 1);
    EXPECT_TRUE(r.is_contiguous());
}

TEST(TensorView, WriteThroughViewChangesTensor) {
    Tensor t = Tensor::zeros({3, 4});
    t.view().row(2).data()[3] = 7.0f;
    EXPECT_EQ(t.data()[2 * 4 + 3], 7.0f);
}

TEST(TensorView, SliceKeepsStrides) {
    Tensor t({5, 4});
    const TensorView s = t.view().slice(1, 3);
    EXPECT_EQ(s.data(), t.data() + 4);
    EXPECT_EQ(s.shape(0), 2);
    EXPECT_EQ(s.shape(1), 4);
    EXPECT_EQ(s.stride(0), 4);
    EXPECT_TRUE(s.is_contiguous());
    EXPECT_EQ(t.view().slice(2, 2).numel(), 0);  // empty slice is allowed
}

// One attention head out of a [seq, n_heads * head_dim] buffer: a strided view.
TEST(TensorView, HeadViewIsNotContiguous) {
    constexpr std::int64_t seq = 3, n_heads = 2, head_dim = 4;
    Tensor t({seq, n_heads * head_dim});
    for (std::int64_t i = 0; i < t.numel(); ++i) {
        t.data()[i] = static_cast<float>(i);
    }
    const std::int64_t h = 1;
    const TensorView head(t.data() + h * head_dim, 2, {seq, head_dim, 0, 0},
                          {n_heads * head_dim, 1, 0, 0});
    EXPECT_FALSE(head.is_contiguous());
    // Element (s, j) of head 1 is element (s, 4 + j) of the full buffer.
    const TensorView second_token = head.row(1);
    EXPECT_EQ(second_token.data()[0], 12.0f);  // (1, 4)
    EXPECT_EQ(second_token.data()[3], 15.0f);  // (1, 7)
}

TEST(TensorView, ConstViewFromConstTensor) {
    Tensor t = Tensor::zeros({2, 2});
    const Tensor& ct = t;
    const ConstTensorView cv = ct.view();        // const tensor hands out read-only views
    const ConstTensorView converted = t.view();  // writable converts to read-only
    EXPECT_EQ(cv.data(), converted.data());
}

TEST(TensorDeathTest, BadShapesAbort) {
    EXPECT_DEATH(Tensor({0, 3}), "check failed");
    EXPECT_DEATH(Tensor({-1}), "check failed");
    EXPECT_DEATH(Tensor({1, 1, 1, 1, 1}), "rank must be 1..4");
    // 2^62 elements fits in int64, but 2^62 * 4 bytes wraps size_t to 0: must abort, not
    // allocate a tiny buffer.
    EXPECT_DEATH(Tensor({std::int64_t{1} << 31, std::int64_t{1} << 31}), "tensor too large");
}

TEST(TensorDeathTest, OutOfRangeAborts) {
    Tensor t({3, 4});
    EXPECT_DEATH(t.view().row(3), "row index out of range");
    EXPECT_DEATH(t.view().slice(2, 5), "slice range out of bounds");
    EXPECT_DEATH(t.shape(2), "dimension out of range");
}

}  // namespace
}  // namespace bibbity
