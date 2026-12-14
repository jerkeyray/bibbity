#pragma once

#include <cstdint>
#include <vector>

#include "runtime/weight.h"

namespace bibbity::research {

// Experimental, in-memory W4A8 projection. The checkpoint stays unchanged.
// Supports the text model's dense shapes (rows divisible by 4, columns by 64).
class Int4Matrix {
  public:
    explicit Int4Matrix(Bf16Matrix w, Int4Scale mode = Int4Scale::Peak);
    std::int64_t bytes() const { return static_cast<std::int64_t>(tiles_.size() * sizeof(Tile)); }

    struct Activation {
        float scale;
        std::int8_t values[64];
    };
    // Finite inputs only. Scratch needs one block per 64 columns. No allocations.
    void matvec(const float* x, float* y, std::vector<Activation>& scratch) const;

    // All rows or a vocabulary slice. Each token uses the same accumulation
    // order, including when verification shares a weight tile across tokens.
    void project(const float* x, float* y, std::int64_t tokens, std::int64_t first,
                 std::int64_t count) const;
    void unpack_row(std::int64_t row, float* out) const;
    static constexpr int max_cols = 4096;
    struct PairBlock;  // two tokens' activations for one group, interleaved for SMMLA

  private:
    template <int N>
    void batch(const float* x, float* y, std::int64_t first, std::int64_t count,
               Activation* scratch) const;
    // Prefill: two tokens per SMMLA operand, unpacking each weight tile once per eight tokens.
    void wide(const float* x, float* y, std::int64_t tokens, std::int64_t first,
              std::int64_t count) const;
    struct Tile {
        float scale[4];
        std::uint8_t packed[4][32];  // lower nibble j, upper nibble j + 32
    };
    static_assert(sizeof(Tile) == 144);
    std::int64_t rows_, groups_;
    std::vector<Tile> tiles_;
};

}  // namespace bibbity::research
