#pragma once

#include <atomic>
#include <cstdint>

namespace bibbity::test {

// Totals since program start, kept by the replaced operator new/delete in alloc_counter.cpp.
std::int64_t allocations();
std::int64_t deallocations();

// The live allocation count, for the trace (bibbity::g_alloc_counter).
std::atomic<std::int64_t>* allocation_counter();

// Counts what happens between construction and the call:
//
//     AllocCounter c;
//     Tensor b = std::move(a);
//     EXPECT_EQ(c.allocs(), 0);
//
// Read the count before any EXPECT that could fail: a failing EXPECT allocates its message.
class AllocCounter {
  public:
    AllocCounter() : allocs_at_start_(allocations()), frees_at_start_(deallocations()) {}

    std::int64_t allocs() const { return allocations() - allocs_at_start_; }
    std::int64_t frees() const { return deallocations() - frees_at_start_; }

  private:
    std::int64_t allocs_at_start_;
    std::int64_t frees_at_start_;
};

}  // namespace bibbity::test
