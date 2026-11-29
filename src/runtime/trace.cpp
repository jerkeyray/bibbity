#include "runtime/trace.h"

namespace bibbity {

Trace& trace() {
    static Trace t;
    return t;
}

void Trace::enable(bool on) {
    on_ = on;
    if (on) {
        entries_.reserve(64);  // so recording doesn't allocate inside the ops it measures
    }
}

void Trace::add(std::string_view name, std::int64_t ns, std::int64_t bytes, std::int64_t allocs) {
    for (TraceEntry& e : entries_) {
        if (e.name == name) {
            e.calls += 1;
            e.ns += ns;
            e.bytes += bytes;
            e.allocs += allocs;
            return;
        }
    }
    entries_.push_back(TraceEntry{name, 1, ns, bytes, allocs});
}

}  // namespace bibbity
