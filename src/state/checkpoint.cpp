#include "state/checkpoint.h"

#include <algorithm>

#include "runtime/check.h"

namespace bibbity {

std::int64_t StateCheckpoint::bytes() const {
    std::int64_t b = 0;
    for (const DeltaNetState& d : delta) {
        if (!d.s.empty()) b += (d.s.numel() + d.conv.numel()) * 4;
    }
    return b;
}

StateCheckpoint save_checkpoint(const ModelState& s) {
    StateCheckpoint c;
    c.pos = s.pos;
    c.delta.resize(s.delta.size());
    for (std::size_t l = 0; l < s.delta.size(); ++l) {
        if (s.delta[l].s.empty()) continue;  // attention layer
        c.delta[l].conv = s.delta[l].conv.clone();
        c.delta[l].s = s.delta[l].s.clone();
    }
    return c;
}

void snapshot_into(const ModelState& s, StateCheckpoint& dst) {
    if (dst.delta.size() != s.delta.size()) dst.delta.resize(s.delta.size());
    dst.pos = s.pos;
    for (std::size_t l = 0; l < s.delta.size(); ++l) {
        const DeltaNetState& from = s.delta[l];
        DeltaNetState& to = dst.delta[l];
        if (from.s.empty()) continue;
        if (to.s.empty()) {
            to.s = from.s.clone();
            to.conv = from.conv.clone();
            continue;
        }
        std::copy_n(from.s.data(), from.s.numel(), to.s.data());
        std::copy_n(from.conv.data(), from.conv.numel(), to.conv.data());
    }
}

void restore_checkpoint(const StateCheckpoint& ckpt, ModelState& s) {
    BIBBITY_CHECK(ckpt.delta.size() == s.delta.size(), "restore_checkpoint: layer count differs");
    for (std::size_t l = 0; l < s.delta.size(); ++l) {
        const DeltaNetState& from = ckpt.delta[l];
        DeltaNetState& to = s.delta[l];
        BIBBITY_CHECK(from.s.empty() == to.s.empty(), "restore_checkpoint: layer types differ");
        if (from.s.empty()) continue;
        BIBBITY_CHECK(from.s.numel() == to.s.numel() && from.conv.numel() == to.conv.numel(),
                      "restore_checkpoint: state sizes differ");
        std::copy_n(from.s.data(), from.s.numel(), to.s.data());
        std::copy_n(from.conv.data(), from.conv.numel(), to.conv.data());
    }
    s.pos = ckpt.pos;
}

}  // namespace bibbity
