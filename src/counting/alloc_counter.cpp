// Replaces the global operator new and delete for the binary it's linked into (the CLI and
// the allocation tests, never the library), so every heap allocation goes through here and
// gets counted.
//
// C++ lets a program define these functions itself; the program's definitions then replace
// the standard library's. There are many forms, and each one has to be replaced, or that
// form silently isn't counted:
//   - plain and array:          new(size), new[](size)
//   - nothrow:                  new(size, nothrow), returns null instead of throwing
//   - aligned (C++17):          new(size, align_val_t), used for alignment above 16 bytes.
//                               Tensor uses this one (128). Forget it and every tensor
//                               allocation counts as 0, so the tests would prove nothing.
//   - every matching delete, including the sized ones the compiler may call.

#include "counting/alloc_counter.h"

#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <new>

namespace {

// Atomic so threads allocating at the same time (the thread pool's workers) don't lose counts.
// Relaxed: only the totals matter, not their order relative to other memory.
std::atomic<std::int64_t> g_allocs{0};
std::atomic<std::int64_t> g_frees{0};

void* counted_alloc(std::size_t size) {
    g_allocs.fetch_add(1, std::memory_order_relaxed);
    // operator new must return a unique pointer even for size 0; malloc(0) may return null.
    return std::malloc(size == 0 ? 1 : size);
}

void* counted_alloc_aligned(std::size_t size, std::align_val_t align) {
    g_allocs.fetch_add(1, std::memory_order_relaxed);
    std::size_t a = static_cast<std::size_t>(align);
    if (a < sizeof(void*)) {
        a = sizeof(void*);  // posix_memalign's minimum
    }
    void* p = nullptr;
    if (posix_memalign(&p, a, size == 0 ? 1 : size) != 0) {
        return nullptr;
    }
    return p;
}

void counted_free(void* p) noexcept {
    if (p != nullptr) {
        g_frees.fetch_add(1, std::memory_order_relaxed);
        std::free(p);  // posix_memalign memory is also released with free
    }
}

}  // namespace

namespace bibbity::test {

std::int64_t allocations() {
    return g_allocs.load(std::memory_order_relaxed);
}
std::int64_t deallocations() {
    return g_frees.load(std::memory_order_relaxed);
}
std::atomic<std::int64_t>* allocation_counter() {
    return &g_allocs;
}

}  // namespace bibbity::test

// ---- new: throwing forms throw std::bad_alloc on failure, nothrow forms return null ----

void* operator new(std::size_t size) {
    if (void* p = counted_alloc(size)) {
        return p;
    }
    throw std::bad_alloc();
}

void* operator new[](std::size_t size) {
    if (void* p = counted_alloc(size)) {
        return p;
    }
    throw std::bad_alloc();
}

void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
    return counted_alloc(size);
}

void* operator new[](std::size_t size, const std::nothrow_t&) noexcept {
    return counted_alloc(size);
}

void* operator new(std::size_t size, std::align_val_t align) {
    if (void* p = counted_alloc_aligned(size, align)) {
        return p;
    }
    throw std::bad_alloc();
}

void* operator new[](std::size_t size, std::align_val_t align) {
    if (void* p = counted_alloc_aligned(size, align)) {
        return p;
    }
    throw std::bad_alloc();
}

void* operator new(std::size_t size, std::align_val_t align, const std::nothrow_t&) noexcept {
    return counted_alloc_aligned(size, align);
}

void* operator new[](std::size_t size, std::align_val_t align, const std::nothrow_t&) noexcept {
    return counted_alloc_aligned(size, align);
}

// ---- delete: every form ends in counted_free ----

void operator delete(void* p) noexcept {
    counted_free(p);
}
void operator delete[](void* p) noexcept {
    counted_free(p);
}
void operator delete(void* p, std::size_t) noexcept {
    counted_free(p);
}
void operator delete[](void* p, std::size_t) noexcept {
    counted_free(p);
}
void operator delete(void* p, const std::nothrow_t&) noexcept {
    counted_free(p);
}
void operator delete[](void* p, const std::nothrow_t&) noexcept {
    counted_free(p);
}
void operator delete(void* p, std::align_val_t) noexcept {
    counted_free(p);
}
void operator delete[](void* p, std::align_val_t) noexcept {
    counted_free(p);
}
void operator delete(void* p, std::size_t, std::align_val_t) noexcept {
    counted_free(p);
}
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept {
    counted_free(p);
}
void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept {
    counted_free(p);
}
void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept {
    counted_free(p);
}
