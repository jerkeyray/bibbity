#pragma once
// A small seeded RNG whose output is the same on every platform and standard library
// (FR-12).
//
// Why not <random>: std::mt19937_64's bit stream is fixed by the standard, but
// std::uniform_real_distribution isn't. libc++ and libstdc++ turn the same bits into
// different floats. So we make the bits ourselves (xoshiro256**) and turn them into
// [0, 1) ourselves.
//
// xoshiro256** (Blackman and Vigna, 2018): 256 bits of state, four 64-bit words. A few
// shifts, xors and one multiply per number. Fast, passes BigCrush, period 2^256 - 1.
// It's not cryptographic, and doesn't need to be.
//
// Seeding: the state must never be all zero, and nearby seeds (0, 1, 2) should give
// unrelated streams. splitmix64 does both: it scrambles a counter into 64-bit outputs,
// and its outputs fill the four state words.

#include <cstdint>

namespace bibbity {

class Rng {
public:
    explicit Rng(std::uint64_t seed) {
        std::uint64_t x = seed;
        for (std::uint64_t& w : s_) w = splitmix64(x);
    }

    // The next 64 random bits.
    std::uint64_t next() {
        const std::uint64_t result = rotl(s_[1] * 5, 7) * 9;
        const std::uint64_t t = s_[1] << 17;
        s_[2] ^= s_[0];
        s_[3] ^= s_[1];
        s_[1] ^= s_[2];
        s_[0] ^= s_[3];
        s_[2] ^= t;
        s_[3] = rotl(s_[3], 45);
        return result;
    }

    // Uniform in [0, 1): the top 53 bits as a double's mantissa. Every value is a multiple
    // of 2^-53, so 1.0 is impossible and the result is exact (no rounding, so it's the same
    // everywhere).
    double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }

private:
    static std::uint64_t rotl(std::uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

    // Advances x and returns a scrambled copy of it.
    static std::uint64_t splitmix64(std::uint64_t& x) {
        std::uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    std::uint64_t s_[4];
};

}  // namespace bibbity
