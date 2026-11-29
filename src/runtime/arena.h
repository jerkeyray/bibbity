#pragma once

// Scratch arena: one buffer allocated once, handed out by bumping a pointer.
//
// The forward pass needs many temporaries (projection outputs, scores, FFN activations).
// Allocating them as Tensors costs a heap allocation each, every call. With an arena the
// heap is touched once, at startup; a decode step then allocates nothing (PR-3).
//
// Allocation is stack-like: take a mark, allocate, release back to the mark. The forward
// pass releases each layer's temporaries before the next layer, so the arena only has to
// hold the biggest layer, not all of them.
//
//     const Arena::Mark m = arena.mark();
//     TensorView tmp = arena.alloc({T, 3584});
//     ...
//     arena.release(m);  // tmp is now invalid
//
// Running out is a sizing bug (the size comes from the config and the max chunk), so it
// aborts with BIBBITY_CHECK instead of growing.

#include <cstddef>
#include <cstdint>
#include <initializer_list>

#include "runtime/tensor.h"

namespace bibbity {

class Arena {
  public:
    using Mark = std::int64_t;  // a position in the buffer, in floats

    Arena() = default;
    explicit Arena(std::int64_t floats);

    // A contiguous, 128-byte-aligned, uninitialized view of `shape`.
    TensorView alloc(std::initializer_list<std::int64_t> shape);

    Mark mark() const { return used_; }
    void release(Mark m);  // everything allocated after `m` becomes invalid
    void reset() { release(0); }

    std::int64_t capacity() const { return buf_.numel(); }
    std::int64_t used() const { return used_; }
    std::int64_t high_water() const { return high_water_; }  // MR-3: allocated vs used

  private:
    Tensor buf_;  // 1-D, 128-byte aligned
    std::int64_t used_ = 0;
    std::int64_t high_water_ = 0;
};

}  // namespace bibbity
