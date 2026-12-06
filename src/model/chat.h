#pragma once
// A chat conversation kept in memory between turns.
//
// Each turn gets the whole conversation as token ids (the front end renders it with the chat
// template). Most of it was already computed last turn, so the session only prefills what's
// new:
//   - if the new ids extend exactly what the state has absorbed, it just continues;
//   - otherwise it goes back to its snapshot: the DeltaNet state saved where the previous
//     assistant turn started (`header_end`), with the KV cache trimmed to the same position.
//     Qwen's template re-renders earlier replies without the empty thinking tags the model
//     generated them after, so this is the normal case: the previous reply and the new
//     message are prefilled, everything before them is reused;
//   - if even that doesn't match, it starts over.
// Chunked prefill is exact and the snapshot is an exact copy, so a turn's reply is identical
// to computing the whole conversation from scratch (E2E.ChatTurnEqualsFromScratch).
//
// Greedy replies use speculative decoding with adaptive draft length; sampled replies use
// plain decode steps.

#include <cstdint>
#include <functional>
#include <optional>
#include <span>

#include "loader/config.h"
#include "model/speculative.h"
#include "model/weights.h"
#include "sample/sampler.h"
#include "state/checkpoint.h"

namespace bibbity {

struct TurnStats {
    std::int64_t tokens = 0;     // generated
    std::int64_t prefilled = 0;  // conversation tokens computed this turn
    std::int64_t reused = 0;     // conversation tokens reused from earlier turns
    double prefill_ms = 0;
    double decode_ms = 0;
    std::int64_t drafted = 0;
    std::int64_t accepted = 0;
    bool ended = false;  // stopped at eos (else at max_new)
};

class ChatSession {
  public:
    // sampling: nullopt = greedy (with speculative decoding).
    ChatSession(const ModelWeights& w, const ModelConfig& c, std::int64_t max_context,
                std::optional<SamplingParams> sampling);

    // conversation: every token id so far, ending with the assistant's turn header (and
    // thinking tags). header_end: index just past "<|im_start|>assistant\n" of this turn, where
    // the session snapshots the state for the next turn. Streams each reply token to on_token.
    TurnStats turn(std::span<const std::int32_t> conversation, std::int64_t header_end,
                   std::int64_t max_new, std::int32_t eos,
                   const std::function<void(std::int32_t)>& on_token);

    void reset();
    std::int64_t max_context() const { return max_context_; }

  private:
    const ModelWeights& w_;
    const ModelConfig& c_;
    std::int64_t max_context_;
    std::optional<Sampler> sampler_;
    SpeculativeDecoder spec_;
    StateCheckpoint snap_;  // DeltaNet state at snap_pos_ (valid if snap_pos_ > 0)
    std::int64_t snap_pos_ = 0;
};

}  // namespace bibbity
