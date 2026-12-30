// Analytic lights, shadows, clusters, probes. Used by deferred lighting, the lite forward shader for
// planar/probe views, and froxel injection.
#ifndef AETHER_LIGHTING_HLSLI
#define AETHER_LIGHTING_HLSLI
#include "common.hlsli"
#include "brdf.hlsli"
#include "phase.hlsli"

// --- Orbital searchlights --------------------------------------------------------------------------
// Directional light masked to a few moving discs: columns of light reaching down from orbit.
float BeamMask(float3 posRel) {
    float2 q = posRel.xy - gFrame.sunDir.xy / max(gFrame.sunDir.z, 0.1) * (posRel.z + gFrame.cameraPos.z);
    float m = 0;
    for (uint i = 0; i < gFrame.beamCount; ++i) {
        float4 b = gFrame.beams[i];
        m = max(m, b.w * (1.0 - smoothstep(b.z * 0.86, b.z, length(q - b.xy))));
    }
    return lerp(gFrame.sunAmbient, 1.0, m);
}

static const float2 kVogel8[8] = {
    float2(0.2500, 0.0000), float2(-0.3194, 0.2926), float2(0.0489, -0.5569), float2(0.4024, 0.5249),
    float2(-0.7386, -0.1305), float2(0.6996, -0.4454), float2(-0.2342, 0.8703), float2(-0.4463, -0.8594)};

float CascadeCompare(uint c, float2 uv, float z) {
    return TEX2DARRAY(gFrame.texShadow).SampleCmpLevelZero(SAMPCMP(AE_SAMP_SHADOW), float3(uv, c), z);
}

float SunShadow(float3 posRel, float3 N, float viewZ, float noise, uint taps) {
    if (viewZ >= gFrame.cascadeSplits[AE_CASCADES - 1]) return 1.0;
    uint c = 0;
    while (c < AE_CASCADES - 1 && viewZ > gFrame.cascadeSplits[c]) ++c;
    // Dithered cascade blend over the last 8%.
    float edge = gFrame.cascadeSplits[c];
    if (c < AE_CASCADES - 1 && viewZ > edge * (0.92 + 0.08 * noise)) ++c;
    float texel = gFrame.cascadeTexel[c];
    float NoL = saturate(dot(N, gFrame.sunDir));
    float3 p = posRel + N * texel * (0.6 + 1.6 * sqrt(saturate(1.0 - NoL * NoL))) + gFrame.sunDir * texel * 0.4;
    float4 clip = mul(gFrame.cascadeViewProj[c], float4(p, 1));
    float2 uv = clip.xy * 0.5 + 0.5;
    if (taps <= 1u) return CascadeCompare(c, uv, clip.z);
    uint w, h, layers;
    TEX2DARRAY(gFrame.texShadow).GetDimensions(w, h, layers);
    float s, k;
    sincos(noise * 6.2831853, s, k);
    float2x2 rot = float2x2(k, -s, s, k);
    float sum = 0;
    for (uint i = 0; i < taps; ++i) sum += CascadeCompare(c, uv + mul(rot, kVogel8[i & 7u]) * (1.9 / float(w)), clip.z);
    return sum / float(taps);
}

float SpotShadow(uint index, float3 posRel, float3 N, float3 L, float dist, float noise, uint taps) {
    uint w, h, layers;
    TEX2DARRAY(gFrame.texSpotShadow).GetDimensions(w, h, layers);
    float texel = 1.2 * dist / float(w);
    float3 p = posRel + N * texel * 1.5 + L * (texel + 0.02);
    float4 clip = mul(gFrame.spotViewProj[index], float4(p, 1));
    if (clip.w <= 0.05) return 1.0;
    float3 q = clip.xyz / clip.w;
    float2 uv = q.xy * 0.5 + 0.5;
    if (any(uv < 0.0) || any(uv > 1.0)) return 1.0;
    float s, k;
    sincos(noise * 6.2831853, s, k);
    float2x2 rot = float2x2(k, -s, s, k);
    float sum = 0;
    for (uint i = 0; i < taps; ++i)
        sum += TEX2DARRAY(gFrame.texSpotShadow).SampleCmpLevelZero(SAMPCMP(AE_SAMP_SHADOW), float3(uv + mul(rot, kVogel8[i & 7u]) * (taps > 1u ? 1.6 / float(w) : 0.0), index), q.z);
    return sum / float(taps);
}

// --- Punctual, spot and rectangular lights ---------------------------------------------------------
float RangeWindow(float d2, float range) { float x = d2 / (range * range); return Sq(saturate(1.0 - x * x)); }

float3 EdgeIntegral(float3 a, float3 b) {  // Hill & Heitz fit, already divided by 2 pi
    float x = dot(a, b), y = abs(x);
    float v = (0.8543985 + (0.4965155 + 0.0145206 * y) * y) / (3.4175940 + (4.1616724 + y) * y);
    return cross(a, b) * (x > 0.0 ? v : 0.5 * rsqrt(max(1.0 - x * x, 1e-7)) - v);
}
// Vector form factor of a rectangle seen from the origin; |F| = 1 when it fills the hemisphere.
float3 RectFormFactor(float3 c, float3 u, float3 v) {
    float3 a = normalize(c - u - v), b = normalize(c + u - v), d = normalize(c + u + v), e = normalize(c - u + v);
    return EdgeIntegral(a, b) + EdgeIntegral(b, d) + EdgeIntegral(d, e) + EdgeIntegral(e, a);
}
float HorizonWrap(float noL, float s) { return noL >= s ? noL : (noL > -s ? Sq(noL + s) / (4.0 * max(s, 1e-4)) : 0.0); }

// Everything except shadowing. Returns false when the light cannot reach the point.
bool SampleLight(GpuLight l, float3 p, float3 N, float3 R, out LightSample s, out float3 Lout, out float distOut) {
    s = (LightSample)0;
    s.specScale = 1.0;
    float3 to = l.position - p;
    float d2 = dot(to, to);
    Lout = 0;
    distOut = sqrt(d2);
    if (d2 >= l.range * l.range) return false;
    float window = RangeWindow(d2, l.range);
    float d = max(distOut, 1e-3);
    if (l.type == AE_LIGHT_RECT) {
        float facing = -dot(l.dir, to);
        if (facing <= 0.0) return false;
        float3 F = RectFormFactor(to, l.axisU, l.axisV);
        float ff = length(F);
        if (ff <= 1e-7) return false;
        float3 L = F / ff;
        if (dot(L, to) < 0.0) L = -L;  // winding-independent
        Lout = L;
        s.sinAlpha = sqrt(saturate(ff));
        s.noL = HorizonWrap(dot(N, L), s.sinAlpha);
        s.radiance = l.color * (PI * ff * window);
        // Specular: where the reflection ray meets the panel, clamped to its edges.
        float denom = dot(R, l.dir);
        float t = denom < -1e-3 ? dot(to, l.dir) / denom : d;
        float3 hit = R * max(t, 0.0) - to;
        float2 uv = clamp(float2(dot(hit, l.axisU) / dot(l.axisU, l.axisU), dot(hit, l.axisV) / dot(l.axisV, l.axisV)), -1.0, 1.0);
        s.Lspec = normalize(to + l.axisU * uv.x + l.axisV * uv.y);
        return s.noL > 0.0 || dot(N, s.Lspec) > 0.0;
    }
    float3 L = to / d;
    Lout = L;
    float atten = window / max(d2, max(Sq(l.sourceRadius), 1e-4));
    if (l.type == AE_LIGHT_SPOT) {
        float c = dot(-L, l.dir);
        if (c <= l.cosOuter) return false;
        atten *= Sq(saturate((c - l.cosOuter) / max(l.cosInner - l.cosOuter, 1e-3)));
    }
    s.sinAlpha = saturate(l.sourceRadius / d);
    s.noL = HorizonWrap(dot(N, L), s.sinAlpha);
    s.radiance = l.color * atten;
    float3 ray = dot(to, R) * R - to;
    s.Lspec = normalize(to + ray * saturate(l.sourceRadius / max(length(ray), 1e-4)));
    return s.noL > 0.0;
}

// Reversible curve around the bilateral upsample of screen-space reflections: one hot texel cannot own the
// average, yet a neon tube keeps its full energy. Leaving out the inverse costs bright emitters up to 90%.
float3 SsrCompress(float3 c) { return c / (1.0 + Luma(c) / kHotWhite); }
float4 SsrExpand(float4 ssr) {  // premultiplied by confidence
    if (ssr.a < 1e-3) return 0;
    float3 c = ssr.rgb / ssr.a;
    return float4(c / max(1.0 - Luma(c) / kHotWhite, 0.02) * ssr.a, ssr.a);
}

// --- Clusters --------------------------------------------------------------------------------------
uint ClusterSlice(float viewZ) {
    float t = log2(max(viewZ, AE_CLUSTER_NEAR) / AE_CLUSTER_NEAR) / log2(AE_CLUSTER_FAR / AE_CLUSTER_NEAR);
    return min(uint(t * float(AE_CLUSTER_Z)), AE_CLUSTER_Z - 1u);
}
uint ClusterOffset(float2 uv, float viewZ) {
    uint2 c = min(uint2(saturate(uv) * float2(AE_CLUSTER_X, AE_CLUSTER_Y)), uint2(AE_CLUSTER_X - 1, AE_CLUSTER_Y - 1));
    return ((ClusterSlice(viewZ) * AE_CLUSTER_Y + c.y) * AE_CLUSTER_X + c.x) * AE_LIGHT_WORDS * 4u;
}

// --- Image-based light -----------------------------------------------------------------------------
float3 ShDiffuse(float3 n) {  // irradiance / pi, coefficients are pre-convolved
    StructuredBuffer<float4> c = AE_BUF(bufFloat4, gFrame.bufSH);
    float3 r = c[0].rgb * 0.282095;
    r += (c[1].rgb * n.y + c[2].rgb * n.z + c[3].rgb * n.x) * 0.488603;
    r += (c[4].rgb * n.x * n.y + c[5].rgb * n.y * n.z + c[7].rgb * n.x * n.z) * 1.092548;
    r += c[6].rgb * 0.315392 * (3.0 * n.z * n.z - 1.0) + c[8].rgb * 0.546274 * (n.x * n.x - n.y * n.y);
    return max(r, 0.0);
}
float3 ProbeSpecular(float3 posRel, float3 R, float roughness) {
    // Box projection: treat the canyon around the capture point as a room.
    float3 p = posRel - gFrame.probePos;
    float3 inv = 1.0 / select(abs(R) < 1e-4, 1e-4, R);
    float3 t = max((gFrame.probeHalf - p) * inv, (-gFrame.probeHalf - p) * inv);
    float dist = min(t.x, min(t.y, t.z));
    float3 dir = dist > 0.0 ? p + R * dist : R;
    return TEXCUBE(gFrame.texProbe).SampleLevel(SAMP(AE_SAMP_LINEAR_CLAMP), dir, saturate(roughness) * (gFrame.probeMips - 1.0)).rgb * gFrame.preExposure;
}
#endif
