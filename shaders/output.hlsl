// Diegetic visor HUD (in scene HDR, before bloom) and the final tonemap: exposure, bloom, streaks,
// AgX-style curve or ST.2084 PQ, and a triangular dither that removes 8-bit banding from fog gradients.
#include "common.hlsli"

// --- HUD -------------------------------------------------------------------------------------------
struct HudPush {
    uint src, dst;
    float exposure;     // stored value -> display linear
    float level;        // HUD white, display linear
    float speedKmh, grip, heat, heading;
    uint enabled;
    float shake;
};
#ifdef HUD
AE_PUSH(HudPush, pc);

float Band(float d, float w, float px) { return saturate((w - abs(d)) / px + 0.5); }
float Seg(float2 p, float2 a, float2 b, float w, float px) {
    float2 q = p - a, d = b - a;
    return saturate((w - length(q - d * saturate(dot(q, d) / dot(d, d)))) / px + 0.5);
}
float Digit(float2 p, uint n, float px) {  // seven segments on a 1 x 2 cell, origin top-left
    static const uint kMask[10] = {0x77, 0x24, 0x5d, 0x6d, 0x2e, 0x6b, 0x7b, 0x25, 0x7f, 0x6f};
    uint m = kMask[n];
    const float w = 0.10;
    float v = 0;
    if (m & 1u) v = max(v, Seg(p, float2(0.15, 0.0), float2(0.85, 0.0), w, px));
    if (m & 2u) v = max(v, Seg(p, float2(0.0, 0.15), float2(0.0, 0.85), w, px));
    if (m & 4u) v = max(v, Seg(p, float2(1.0, 0.15), float2(1.0, 0.85), w, px));
    if (m & 8u) v = max(v, Seg(p, float2(0.15, 1.0), float2(0.85, 1.0), w, px));
    if (m & 16u) v = max(v, Seg(p, float2(0.0, 1.15), float2(0.0, 1.85), w, px));
    if (m & 32u) v = max(v, Seg(p, float2(1.0, 1.15), float2(1.0, 1.85), w, px));
    if (m & 64u) v = max(v, Seg(p, float2(0.15, 2.0), float2(0.85, 2.0), w, px));
    return v;
}
float Arc(float2 p, float r, float w, float a0, float a1, float px) {
    float a = atan2(p.x, -p.y);
    return Band(length(p) - r, w, px) * step(a0, a) * step(a, a1);
}

float4 Hud(float2 uv, float px) {  // rgb colour, a coverage; uv in screen heights, y down
    const float3 cyan = float3(0.30, 0.85, 1.00), amber = float3(1.00, 0.55, 0.12), red = float3(1.00, 0.14, 0.10);
    float aspect = gFrame.outputSize.x * gFrame.invOutputSize.y;
    float2 q = uv - float2(aspect * 0.5, 0.5);
    q *= 1.0 + 0.10 * dot(q, q);  // projected on a curved visor
    float3 c = 0;
    float a = 0;
    // Speed: arc with ticks and digits, bottom centre-left.
    float2 s = q - float2(-0.36, 0.33);
    float frac01 = saturate(gFrame.speedKmh / 420.0);
    const float A = 2.2;
    float track = Arc(s, 0.115, 0.0012, -A, A, px);
    float fill = Arc(s, 0.108, 0.0035, -A, -A + 2.0 * A * frac01, px);
    float ang = atan2(s.x, -s.y), tick = abs(frac((ang + A) / (2.0 * A) * 14.0 + 0.5) - 0.5) / 14.0 * 2.0 * A * 0.115;
    float ticks = Band(tick, 0.0008, px) * Band(length(s) - 0.121, 0.004, px) * step(-A - 0.02, ang) * step(ang, A + 0.02);
    float3 sc = lerp(cyan, amber, smoothstep(0.55, 0.9, frac01));
    float m = max(track * 0.5, max(fill, ticks * 0.7));
    c += sc * m; a = max(a, m);
    uint sp = uint(gFrame.speedKmh + 0.5);
    for (int d = 0; d < 3; ++d) {
        uint digit = d == 0 ? sp / 100u : (d == 1 ? (sp / 10u) % 10u : sp % 10u);
        if ((d == 0 && sp < 100u) || (d == 1 && sp < 10u)) continue;
        float2 g = (s - float2(-0.052 + 0.041 * float(d), -0.024)) / 0.026;
        g.x += (g.y - 1.0) * 0.12;
        float v = Digit(g, digit, px / 0.026);
        c += cyan * v; a = max(a, v);
    }
    // Grip: drops with wetness and aquaplaning, so the readout explains the handling.
    float2 r = q - float2(0.36, 0.33);
    float3 gc = lerp(red, cyan, smoothstep(0.35, 0.75, pc.grip));
    float g = max(Arc(r, 0.115, 0.0012, -A, A, px) * 0.5, Arc(r, 0.108, 0.0035, -A, -A + 2.0 * A * saturate(pc.grip), px));
    float2 drop = r - float2(0, 0.005);
    float dropD = length(float2(drop.x, drop.y)) - 0.017 * saturate(1.0 - max(-drop.y, 0.0) * 14.0);
    g = max(g, Band(dropD, 0.0011, px));
    g = max(g, saturate(-dropD / px) * step(0.017 - 0.034 * gFrame.puddleLevel, drop.y) * 0.45);
    c += gc * g; a = max(a, g);
    // Heat: five chevrons, top centre; the active one pulses.
    for (int k = 0; k < 5; ++k) {
        float2 h = q - float2((float(k) - 2.0) * 0.040, -0.415);
        float v = max(Seg(h, float2(-0.011, 0.007), float2(0, -0.007), 0.0021, px), Seg(h, float2(0, -0.007), float2(0.011, 0.007), 0.0021, px));
        float lit = saturate(pc.heat - float(k));
        float pulse = (float(k) == ceil(pc.heat) - 1.0) ? 0.65 + 0.35 * sin(gFrame.time * 9.0) : 1.0;
        v *= lit > 0.0 ? pulse : 0.22;
        c += (lit > 0.0 ? red : cyan) * v; a = max(a, v);
    }
    // Compass ribbon.
    float2 b = q - float2(0, -0.455);
    float deg = pc.heading * 57.29578 + b.x * 130.0;
    float major = Band((abs(frac(deg / 45.0 + 0.5) - 0.5)) * 45.0 / 130.0, 0.0010, px) * Band(b.y, 0.009, px);
    float minor = Band((abs(frac(deg / 9.0 + 0.5) - 0.5)) * 9.0 / 130.0, 0.0006, px) * Band(b.y + 0.004, 0.004, px);
    float rib = max(major, minor * 0.6) * smoothstep(0.24, 0.12, abs(b.x));
    c += cyan * rib; a = max(a, rib);
    // Reticle.
    float dotR = Band(length(q) - 0.0085, 0.0008, px) * 0.6 + saturate((0.0013 - length(q)) / px + 0.5);
    c += cyan * dotR; a = max(a, saturate(dotR));
    return float4(c, a);
}

[numthreads(8, 8, 1)]
void HudCS(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gFrame.outputSize))) return;
    float3 c = TEX2D(pc.src).Load(int3(id.xy, 0)).rgb;
    if (pc.enabled) {
        float px = gFrame.invOutputSize.y * 1.2;
        float4 h = Hud((float2(id.xy) + 0.5) * gFrame.invOutputSize.y, px);
        c = c * (1.0 - 0.35 * saturate(h.a)) + h.rgb * (pc.level / pc.exposure);
    }
    RW2D(pc.dst)[id.xy] = float4(c, 1);
}
#else

// --- Tonemap ---------------------------------------------------------------------------------------
struct TonePush {
    uint src, bloom, streak, dst;
    float exposure;
    float bloomIntensity, streakIntensity;
    uint hdr10;
    float paperWhite, peak;
    uint ditherOn;
    float vignette;
    uint raw;           // 1 = write the input unmodified (debug views)
};
AE_PUSH(TonePush, pc);

// AgX base transform (Sobotka), polynomial fit by B. Wrensch (MIT). Bright saturated neon rolls off to
// white instead of clipping to a flat primary, which is what keeps signage readable.
float3 AgX(float3 c) {
    const float3x3 inset = float3x3(0.842479062253094, 0.0784335999999992, 0.0792237451477643,
                                    0.0423282422610123, 0.878468636469772, 0.0791661274605434,
                                    0.0423756549057051, 0.0784336, 0.879142973793104);
    const float3x3 outset = float3x3(1.19687900512017, -0.0980208811401368, -0.0990297440797205,
                                     -0.0528968517574562, 1.15190312990417, -0.0989611768448433,
                                     -0.0529716355144438, -0.0980434501171241, 1.15107367264116);
    const float lo = -12.47393, hi = 4.026069;
    float3 x = saturate((clamp(log2(max(mul(inset, c), 1e-10)), lo, hi) - lo) / (hi - lo));
    float3 x2 = x * x, x4 = x2 * x2;
    float3 v = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
    // Look: a little more contrast and saturation than the neutral base.
    v = pow(max(v, 0.0), 1.18);
    float l = dot(v, float3(0.2126, 0.7152, 0.0722));
    v = l + 1.28 * (v - l);
    return pow(saturate(mul(outset, v)), 2.2);  // display linear
}
float3 LinearToSrgb(float3 c) { return select(c <= 0.0031308, 12.92 * c, 1.055 * pow(max(c, 1e-8), 1.0 / 2.4) - 0.055); }
float3 PqEncode(float3 nits) {
    float3 y = pow(saturate(nits / 10000.0), 0.1593017578125);
    return pow((0.8359375 + 18.8515625 * y) / (1.0 + 18.6875 * y), 78.84375);
}
float3 HdrCurve(float3 nits, float peak) {  // identity up to 60% of peak, then a smooth shoulder
    float k = 0.6 * peak;
    float m = Max3(nits);
    float r = m <= k ? m : peak - (peak - k) * (peak - k) / (m - k + peak - k);
    return nits * (r / max(m, 1e-4));
}

[numthreads(8, 8, 1)]
void ToneCS(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gFrame.outputSize))) return;
    float2 uv = (float2(id.xy) + 0.5) * gFrame.invOutputSize;
    float3 c = TEX2D(pc.src).Load(int3(id.xy, 0)).rgb;
    if (pc.raw) { RW2D(pc.dst)[id.xy] = float4(saturate(c), 1); return; }
    c *= pc.exposure;
    c += TEX2D(pc.bloom).SampleLevel(SAMP(AE_SAMP_LINEAR_CLAMP), uv, 0).rgb * pc.bloomIntensity;
    c += TEX2D(pc.streak).SampleLevel(SAMP(AE_SAMP_LINEAR_CLAMP), uv, 0).rgb * pc.streakIntensity;
    float2 v = (uv - 0.5) * float2(gFrame.outputSize.x * gFrame.invOutputSize.y / 1.7778, 1.0);
    c *= 1.0 - pc.vignette * smoothstep(0.15, 0.75, dot(v, v));
    float bits;
    if (pc.hdr10) {
        const float3x3 to2020 = float3x3(0.627404, 0.329283, 0.043313, 0.069097, 0.919540, 0.011362, 0.016391, 0.088013, 0.895595);
        c = PqEncode(mul(to2020, HdrCurve(c * pc.paperWhite, pc.peak)));
        bits = 1023.0;
    } else {
        c = LinearToSrgb(AgX(c));
        bits = 255.0;
    }
    if (pc.ditherOn) {
        float a = BlueNoise(id.xy, gFrame.frameIndex), b = BlueNoise(id.xy + uint2(17, 31), gFrame.frameIndex + 11u);
        c += (a + b - 1.0) / bits;  // triangular, +-1 LSB
    }
    RW2D(pc.dst)[id.xy] = float4(saturate(c), 1);
}
#endif
