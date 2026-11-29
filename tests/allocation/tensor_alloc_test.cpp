// Proves, by counting heap allocations, that moves and views never allocate and that
// clone() is the only copy. Runs in its own binary (see CMakeLists.txt).

#include <gtest/gtest.h>

#include <cstdint>
#include <new>
#include <utility>
#include <vector>

#include "counting/alloc_counter.h"
#include "runtime/tensor.h"

namespace bibbity {
namespace {

using test::AllocCounter;

// Stored through a volatile so the optimizer can't delete the allocation in the sanity test.
int* volatile g_sink = nullptr;

std::int64_t by_const_ref(const Tensor& t) {
    return t.numel();
}
std::int64_t by_value(Tensor t) {
    return t.numel();
}  // owns t; frees it on return
Tensor make(std::int64_t n) {
    return Tensor({n});
}

// --- The counter itself works, for both forms Tensor could use ---

TEST(AllocCounter, SeesPlainNew) {
    AllocCounter c;
    g_sink = new int(7);
    const auto allocs = c.allocs();
    delete g_sink;
    EXPECT_EQ(allocs, 1);
    EXPECT_EQ(c.frees(), 1);
}

TEST(AllocCounter, SeesAlignedNew) {
    AllocCounter c;
    void* p = ::operator new(256, std::align_val_t{128});
    const auto allocs = c.allocs();
    ::operator delete(p, std::align_val_t{128});
    EXPECT_EQ(allocs, 1);
    EXPECT_EQ(c.frees(), 1);
}

// --- Tensor ---

TEST(TensorAlloc, ConstructAllocatesOnceDestroyFreesOnce) {
    AllocCounter c;
    {
        const Tensor t({3, 4});
        EXPECT_EQ(c.allocs(), 1);
        EXPECT_EQ(c.frees(), 0);
    }
    EXPECT_EQ(c.frees(), 1);
}

TEST(TensorAlloc, MoveConstructAllocatesNothing) {
    Tensor a({1024});
    AllocCounter c;
    Tensor b(std::move(a));
    EXPECT_EQ(c.allocs(), 0);
    EXPECT_EQ(c.frees(), 0);
}

TEST(TensorAlloc, MoveAssignFreesOnlyTheOldBuffer) {
    Tensor a({1024});
    Tensor b({16});
    AllocCounter c;
    b = std::move(a);
    EXPECT_EQ(c.allocs(), 0);
    EXPECT_EQ(c.frees(), 1);  // b's old 16-float buffer
}

TEST(TensorAlloc, ViewsAllocateNothing) {
    Tensor t({4, 8});
    AllocCounter c;
    const TensorView v = t.view();
    const TensorView r = v.row(1);
    const TensorView s = v.slice(1, 3);
    const ConstTensorView cv = v;
    EXPECT_EQ(c.allocs(), 0);
    EXPECT_EQ(r.numel() + s.numel() + cv.numel(), 8 + 16 + 32);
}

TEST(TensorAlloc, CloneAllocatesOnce) {
    Tensor a({1024});
    AllocCounter c;
    const Tensor b = a.clone();
    EXPECT_EQ(c.allocs(), 1);
    EXPECT_NE(b.data(), a.data());
}

TEST(TensorAlloc, ZerosAllocatesOnce) {
    AllocCounter c;
    const Tensor t = Tensor::zeros({64});  // returned by value: moved or elided, never copied
    EXPECT_EQ(c.allocs(), 1);
}

// --- M1 prove-it: passing a tensor ---
// By value without std::move doesn't compile (copy is deleted), so these are the only ways.

TEST(TensorAlloc, PassByConstRefAllocatesNothing) {
    const Tensor t({256});
    AllocCounter c;
    const auto n = by_const_ref(t);
    EXPECT_EQ(c.allocs(), 0);
    EXPECT_EQ(c.frees(), 0);
    EXPECT_EQ(n, 256);
}

TEST(TensorAlloc, PassByValueWithMoveHandsOverTheBuffer) {
    Tensor t({256});
    AllocCounter c;
    const auto n = by_value(std::move(t));
    EXPECT_EQ(c.allocs(), 0);
    EXPECT_EQ(c.frees(), 1);  // the function owned the buffer and freed it on return
    EXPECT_TRUE(t.empty());   // NOLINT(bugprone-use-after-move)
    EXPECT_EQ(n, 256);
}

TEST(TensorAlloc, ReturnByValueAllocatesOnlyTheTensor) {
    AllocCounter c;
    const Tensor t = make(256);
    EXPECT_EQ(c.allocs(), 1);
    EXPECT_EQ(t.numel(), 256);
}

// When a vector grows, it moves its elements into a new array. Tensor buffers move with
// them: the only allocations are the new tensor and the new array, never tensor copies.
TEST(TensorAlloc, VectorGrowthMovesTensors) {
    std::vector<Tensor> v;
    v.reserve(1);
    v.push_back(Tensor({1024}));
    const float* first = v[0].data();
    AllocCounter c;
    v.push_back(Tensor({1024}));    // capacity 1 -> 2: reallocates
    EXPECT_EQ(c.allocs(), 2);       // the new tensor + the vector's new array
    EXPECT_EQ(c.frees(), 1);        // the vector's old array
    EXPECT_EQ(v[0].data(), first);  // same buffer, just moved into the new array
}

}  // namespace
}  // namespace bibbity
