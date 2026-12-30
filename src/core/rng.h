// Deterministic hashing and random numbers for world generation.
// Only integer state and IEEE add/mul are used, never std:: distributions, so the same seed gives the
// same bits on every compiler. aether_core is built with FP contraction off for the same reason.
#pragma once
#include <cstdint>

namespace aether {

constexpr uint64_t mix64(uint64_t z) {  // SplitMix64 finaliser
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
constexpr uint64_t hashCombine(uint64_t h, uint64_t v) { return mix64(h ^ mix64(v)); }

// PCG32 (O'Neill). Streams are selected by an odd increment.
class Rng {
public:
    explicit Rng(uint64_t seed, uint64_t stream = 0) : inc_((mix64(stream) << 1) | 1u) {
        next();
        state_ += mix64(seed);
        next();
    }
    uint32_t next() {
        uint64_t old = state_;
        state_ = old * 6364136223846793005ull + inc_;
        uint32_t xs = static_cast<uint32_t>(((old >> 18) ^ old) >> 27);
        uint32_t rot = static_cast<uint32_t>(old >> 59);
        return (xs >> rot) | (xs << ((32u - rot) & 31u));
    }
    // Draw at most once per function-call argument list: C++ leaves the evaluation order of arguments open, and
    // g++ and clang really do differ. Braced lists are ordered, so {r.unit(), r.unit()} is fine.
    float unit() { return static_cast<float>(next() >> 8) * (1.0f / 16777216.0f); }  // [0, 1)
    float range(float a, float b) { return a + (b - a) * unit(); }
    int below(int n) { return static_cast<int>((static_cast<uint64_t>(next()) * static_cast<uint64_t>(n)) >> 32); }
    bool chance(float p) { return unit() < p; }

private:
    uint64_t state_ = 0;
    uint64_t inc_;
};

// FNV-1a over raw bytes, used for payload content hashes.
inline uint64_t fnv1a(const void* data, size_t n, uint64_t h = 0xcbf29ce484222325ull) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 0x100000001b3ull;
    return h;
}

}  // namespace aether
