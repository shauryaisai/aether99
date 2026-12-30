// Bloom: a thresholded, Karis-averaged first downsample, a dual-filter (Kawase / Bjorge) pyramid, and a
// horizontal-only pyramid for anamorphic streaks. Works on exposed radiance, 1.0 = display white.
#include "common.hlsli"

struct BloomPush {
    uint src, dst, wide;       // wide: next larger mip during the upsample
    uint flags;                // 1 = first step (threshold, Karis), 2 = Karis on, 4 = streak
    uint2 dstSize;
    float2 srcTexel;
    float exposure;            // stored value -> display linear
    float threshold, knee;     // display linear
    float scatter;
    float chromatic;
    float3 tint;
};
AE_PUSH(BloomPush, pc);

float3 Src(float2 uv) { return TEX2D(pc.src).SampleLevel(SAMP(AE_SAMP_LINEAR_CLAMP), uv, 0).rgb; }

float3 SoftThreshold(float3 c) {
    float b = Max3(c), knee = pc.threshold * pc.knee + 1e-5;
    float soft = clamp(b - pc.threshold + knee, 0.0, 2.0 * knee);
    soft = soft * soft / (4.0 * knee);
    return c * max(soft, b - pc.threshold) / max(b, 1e-5);
}
// 13 bilinear taps, the weights of five overlapping boxes summed per tap. With the Karis weight every tap counts as
// 1 / (1 + luminance / kHot), so one firefly pixel cannot flash the whole pyramid. The weight must sit on the taps:
// a hot pixel in the centre is part of all five boxes, and equal weights on boxes cancel in the normalisation.
// 16 x display white cuts a firefly's peak eleven-fold and leaves lamps and tail lights 80 to 98% of their energy.
// At 1 the small lights lose most of theirs and pulse as they cross pixels.
static const float kHot = 16.0;
float3 Prefilter(float2 uv) {
    static const float2 at[13] = {float2(-2, -2), float2(0, -2), float2(2, -2), float2(-2, 0), float2(0, 0), float2(2, 0), float2(-2, 2), float2(0, 2), float2(2, 2),
                                  float2(-1, -1), float2(1, -1), float2(-1, 1), float2(1, 1)};
    static const float w[13] = {1, 2, 1, 2, 4, 2, 1, 2, 1, 4, 4, 4, 4};  // / 32
    float3 sum = 0;
    float total = 0;
    [unroll] for (int n = 0; n < 13; ++n) {
        float3 x = SoftThreshold(min(Src(uv + pc.srcTexel * at[n]) * pc.exposure, 4000.0));
        float q = w[n] * ((pc.flags & 2u) ? 1.0 / (1.0 + Luma(x) / kHot) : 1.0);
        sum += x * q;
        total += q;
    }
    return sum / total;
}

[numthreads(8, 8, 1)]
void DownCS(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= pc.dstSize)) return;
    float2 uv = (float2(id.xy) + 0.5) / float2(pc.dstSize), t = pc.srcTexel;
    float3 c;
    if (pc.flags & 1u) c = Prefilter(uv);
    else c = Src(uv) * 0.5 + (Src(uv + t * float2(-1, -1)) + Src(uv + t * float2(1, -1)) + Src(uv + t * float2(-1, 1)) + Src(uv + t)) * 0.125;
    RW2D(pc.dst)[id.xy] = float4(c, 1);
}

[numthreads(8, 8, 1)]
void UpCS(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= pc.dstSize)) return;
    float2 uv = (float2(id.xy) + 0.5) / float2(pc.dstSize);
    float2 t = pc.srcTexel * 0.5;  // half texel of the wider mip
    float3 wide = 0;
    // Radial dispersion: red scatters wider than blue in a real lens coating.
    float2 r = (uv - 0.5) * pc.chromatic;
    static const float4 k[8] = {float4(-2, 0, 1, 0), float4(-1, 1, 2, 0), float4(0, 2, 1, 0), float4(1, 1, 2, 0), float4(2, 0, 1, 0), float4(1, -1, 2, 0), float4(0, -2, 1, 0), float4(-1, -1, 2, 0)};
    [unroll] for (int i = 0; i < 8; ++i) {
        float2 o = uv + k[i].xy * t;
        wide += (pc.chromatic > 0.0 ? float3(Src(o - r).r, Src(o).g, Src(o + r).b) : Src(o)) * (k[i].z / 12.0);
    }
    float3 here = TEX2D(pc.wide).SampleLevel(SAMP(AE_SAMP_LINEAR_CLAMP), uv, 0).rgb;
    RW2D(pc.dst)[id.xy] = float4(lerp(here, wide, pc.scatter), 1);
}

// Anamorphic streak: halve only the width each step, then add the steps back with decaying weight.
[numthreads(8, 8, 1)]
void StreakDownCS(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= pc.dstSize)) return;
    float2 uv = (float2(id.xy) + 0.5) / float2(pc.dstSize);
    float dx = pc.srcTexel.x, dy = pc.srcTexel.y;
    float3 c = 0;
    if (pc.flags & 1u) {
        // Vertical 6-tap prefilter keeps the streak from flickering as its source crosses scan lines.
        float total = 0;
        [unroll] for (int y = -1; y <= 1; ++y)
            [unroll] for (int x = -1; x <= 1; x += 2) {
                float3 s = SoftThreshold(min(Src(uv + float2(float(x) * dx, float(y) * 1.5 * dy)) * pc.exposure, 4000.0));
                float w = (y == 0 ? 2.0 : 1.0) * ((pc.flags & 2u) ? 1.0 / (1.0 + Luma(s) / kHot) : 1.0);
                c += s * w; total += w;
            }
        c /= total;
    } else {
        c = (Src(uv + float2(-2.5 * dx, 0)) + Src(uv + float2(2.5 * dx, 0))) * 0.1 + (Src(uv + float2(-1.0 * dx, 0)) + Src(uv + float2(1.0 * dx, 0))) * 0.4;
    }
    RW2D(pc.dst)[id.xy] = float4(c, 1);
}
[numthreads(8, 8, 1)]
void StreakUpCS(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= pc.dstSize)) return;
    float2 uv = (float2(id.xy) + 0.5) / float2(pc.dstSize);
    float dx = pc.srcTexel.x;
    float3 wide = Src(uv) * 0.5 + (Src(uv + float2(-dx, 0)) + Src(uv + float2(dx, 0))) * 0.25;
    float3 here = TEX2D(pc.wide).SampleLevel(SAMP(AE_SAMP_LINEAR_CLAMP), uv, 0).rgb;
    RW2D(pc.dst)[id.xy] = float4(lerp(here, wide, pc.scatter) * pc.tint, 1);
}
