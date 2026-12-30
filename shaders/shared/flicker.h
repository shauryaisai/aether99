// Emissive flicker, shared by C++ (analytic light list) and HLSL (emissive surfaces) so a sign and the
// light it casts always change together.
#ifndef AETHER_FLICKER_H
#define AETHER_FLICKER_H

#ifdef __cplusplus
#include <cmath>
#include <cstdint>
#include "shared/gpu_types.h"
namespace aether::gpu {
#define AE_SHARED_FN inline
inline float ae_frac(float x) { return x - std::floor(x); }
inline float ae_floor(float x) { return std::floor(x); }
inline float ae_sin(float x) { return std::sin(x); }
#else
#define AE_SHARED_FN
float ae_frac(float x) { return frac(x); }
float ae_floor(float x) { return floor(x); }
float ae_sin(float x) { return sin(x); }
#endif

AE_SHARED_FN float aeHash1(float n) {
    float p = ae_frac(n * 0.1031f);
    p = p * (p + 33.33f);
    p = p * (p + p);
    return ae_frac(p);
}

// Radiance multiplier for a flicker class. phase is 0..1 per instance, time in seconds.
AE_SHARED_FN float aeFlicker(uint cls, float phase, float time) {
    float t = time + phase * 37.0f;
    if (cls == AE_FLICKER_BUZZ) {
        float hum = 0.96f + 0.04f * ae_sin(t * 37.7f);
        float drop = aeHash1(ae_floor(t * 14.0f) + phase * 911.0f);
        return drop > 0.985f ? 0.35f : hum;
    }
    if (cls == AE_FLICKER_BROKEN) {
        float slow = aeHash1(ae_floor(t * 0.7f) + phase * 517.0f);
        float fast = aeHash1(ae_floor(t * 19.0f) + phase * 131.0f);
        if (slow < 0.35f) return fast > 0.82f ? 0.9f : 0.04f;
        return fast > 0.94f ? 0.3f : 1.0f;
    }
    if (cls == AE_FLICKER_STROBE) {
        float c = ae_frac(t * 1.25f);           // 0.8 s period, double pulse of 40 ms
        return (c < 0.05f || (c > 0.12f && c < 0.17f)) ? 1.0f : 0.02f;
    }
    if (cls == AE_FLICKER_BREATHE) return 0.75f + 0.25f * ae_sin(t * 1.7f);
    return 1.0f;
}

#ifdef __cplusplus
}  // namespace aether::gpu
#endif
#endif
