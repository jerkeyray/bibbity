#pragma once

// Per-op trace (FR-24): wall time, bytes moved, heap allocations, per named op.
//
//     BIBBITY_TRACE("ffn.down", weight_bytes);   // times the rest of the enclosing scope
//
// Off by default: a scope then costs one predictable branch. On (bibbity generate --trace),
// each scope adds its time, bytes and allocation count to its op's running total.
// Bytes are what the op must read or write (weights plus activations), so time and bytes
// give the op's bandwidth, comparable with the M0 ceiling.
//
// Heap allocations are counted only in a binary that installs a counter: the CLI replaces
// operator new and points g_alloc_counter at its count. Tests and the library don't.
//
// Single-threaded: record from the thread running the forward pass only.

#include <atomic>
#include <chrono>
#include <cstdint>
#include <string_view>
#include <vector>

namespace bibbity {

struct TraceEntry {
    std::string_view name;
    std::int64_t calls = 0;
    std::int64_t ns = 0;
    std::int64_t bytes = 0;
    std::int64_t allocs = 0;
};

class Trace {
  public:
    void enable(bool on);
    bool enabled() const { return on_; }
    void add(std::string_view name, std::int64_t ns, std::int64_t bytes, std::int64_t allocs);
    void clear() { entries_.clear(); }
    const std::vector<TraceEntry>& entries() const { return entries_; }

  private:
    bool on_ = false;
    std::vector<TraceEntry> entries_;  // ~20 ops: a linear search is fine
};

Trace& trace();  // the process-wide trace

// Set by a binary that counts heap allocations (see above); nullptr otherwise.
inline std::atomic<std::int64_t>* g_alloc_counter = nullptr;

class TraceScope {
  public:
    TraceScope(std::string_view name, std::int64_t bytes) : on_(trace().enabled()) {
        if (on_) {
            name_ = name;
            bytes_ = bytes;
            allocs0_ =
                g_alloc_counter != nullptr ? g_alloc_counter->load(std::memory_order_relaxed) : 0;
            t0_ = std::chrono::steady_clock::now();
        }
    }
    ~TraceScope() {
        if (on_) {
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - t0_)
                                .count();
            const std::int64_t allocs =
                g_alloc_counter != nullptr
                    ? g_alloc_counter->load(std::memory_order_relaxed) - allocs0_
                    : 0;
            trace().add(name_, ns, bytes_, allocs);
        }
    }
    TraceScope(const TraceScope&) = delete;
    TraceScope& operator=(const TraceScope&) = delete;

  private:
    bool on_;
    std::string_view name_;
    std::int64_t bytes_ = 0;
    std::int64_t allocs0_ = 0;
    std::chrono::steady_clock::time_point t0_{};
};

#define BIBBITY_TRACE_CAT2(a, b) a##b
#define BIBBITY_TRACE_CAT(a, b) BIBBITY_TRACE_CAT2(a, b)
#define BIBBITY_TRACE(name, bytes) \
    const ::bibbity::TraceScope BIBBITY_TRACE_CAT(bibbity_trace_, __LINE__)((name), (bytes))

}  // namespace bibbity
