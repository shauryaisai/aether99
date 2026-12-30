// Reflection and image pyramids: planar roughness mips, blurred scene-colour mips for SSR, probe
// prefiltering and SH projection.
#include "common.hlsli"
#include "brdf.hlsli"

struct FilterPush {
    uint src, dst;
    uint slice;
    uint flags;          // 1 = first scene-colour step, clamp fireflies
    uint2 srcSize;       // used part of the source mip
    uint2 dstSize;
    float2 srcTexel;     // 1 / full source mip size
    float roughness;
    float scale;
    float nearField;     // probe: closer surfaces count with the solid angle they would have at this distance
};
AE_PUSH(FilterPush, pc);

float4 Tap(float2 px) {
    px = clamp(px, 0.5, float2(pc.srcSize) - 0.5);  // never read outside the used rectangle
    return TEX2DARRAY(pc.src).SampleLevel(SAMP(AE_SAMP_LINEAR_CLAMP), float3(px * pc.srcTexel, pc.slice), 0);
}
// 13-tap filter: overlapping boxes, no blockiness and no shimmer when mips are walked by hit distance.
float4 Down13(float2 c) {
    float4 r = Tap(c) * 0.125;
    r += (Tap(c + float2(-1, -1)) + Tap(c + float2(1, -1)) + Tap(c + float2(-1, 1)) + Tap(c + float2(1, 1))) * 0.125;
    r += (Tap(c + float2(0, -2)) + Tap(c + float2(-2, 0)) + Tap(c + float2(2, 0)) + Tap(c + float2(0, 2))) * 0.0625;
    r += (Tap(c + float2(-2, -2)) + Tap(c + float2(2, -2)) + Tap(c + float2(-2, 2)) + Tap(c + float2(2, 2))) * 0.03125;
    return r;
}
[numthreads(8, 8, 1)]
void PlanarDownCS(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= pc.dstSize)) return;
    RW2DARRAY(pc.dst)[uint3(id.xy, pc.slice)] = Down13((float2(id.xy) + 0.5) * 2.0);
}

float4 Tap2(float2 uv) { return TEX2D(pc.src).SampleLevel(SAMP(AE_SAMP_LINEAR_CLAMP), uv, 0); }
[numthreads(8, 8, 1)]
void ColorDownCS(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= pc.dstSize)) return;
    float2 uv = (float2(id.xy) + 0.5) / float2(pc.dstSize), t = pc.srcTexel;
    float4 a = Tap2(uv + t * float2(-0.75, -0.75)), b = Tap2(uv + t * float2(0.75, -0.75));
    float4 c = Tap2(uv + t * float2(-0.75, 0.75)), d = Tap2(uv + t * float2(0.75, 0.75));
    if (pc.flags & 1u) {
        float4 w = 1.0 / (1.0 + float4(Luma(a.rgb), Luma(b.rgb), Luma(c.rgb), Luma(d.rgb)) / kHotWhite);
        RW2D(pc.dst)[id.xy] = (a * w.x + b * w.y + c * w.z + d * w.w) / dot(w, 1.0);
    } else RW2D(pc.dst)[id.xy] = (a + b + c + d) * 0.25;
}

// --- Probe cube ------------------------------------------------------------------------------------
float3 CubeDir(uint face, float2 uv) {  // uv in -1..1, Vulkan / D3D face order +X -X +Y -Y +Z -Z
    switch (face) {
        case 0: return float3(1, -uv.y, -uv.x);
        case 1: return float3(-1, -uv.y, uv.x);
        case 2: return float3(uv.x, 1, uv.y);
        case 3: return float3(uv.x, -1, -uv.y);
        case 4: return float3(uv.x, -uv.y, 1);
        default: return float3(-uv.x, -uv.y, -1);
    }
}
[numthreads(8, 8, 6)]
void CubeDownCS(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= pc.dstSize) || id.z >= 6u) return;
    float4 s = 0;
    float far = 0;
    for (uint k = 0; k < 4; ++k) {
        float4 t = TEX2DARRAY(pc.src).Load(int4(id.xy * 2u + uint2(k & 1u, k >> 1), id.z, 0));
        float w = (pc.flags & 1u) ? 1.0 / (1.0 + Luma(t.rgb)) : 1.0;  // fireflies from single strobes
        s += float4(t.rgb, 1) * w;
        // Alpha: hit distance in the capture, near-field weight from the first reduction on.
        far += 0.25 * ((pc.flags & 1u) ? saturate(Sq(t.a / max(pc.nearField, 1e-3))) : t.a);
    }
    RW2DARRAY(pc.dst)[id] = float4(s.rgb / s.w, far);
}

[numthreads(8, 8, 6)]
void PrefilterCS(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= pc.dstSize) || id.z >= 6u) return;
    float3 N = normalize(CubeDir(id.z, (float2(id.xy) + 0.5) / float2(pc.dstSize) * 2.0 - 1.0));
    float a = max(Sq(pc.roughness), 0.002), a2 = a * a;
    float3x3 basis = BasisFromNormal(N);
    const uint n = pc.roughness < 0.05 ? 1u : 32u;
    float3 sum = 0;
    float weight = 0;
    for (uint i = 0; i < n; ++i) {
        float2 u = float2((float(i) + 0.5) / float(n), frac(float(i) * 0.61803399));  // golden-ratio spiral
        float phi = 6.2831853 * u.y, q = 1.0 / (1.0 + (a2 - 1.0) * u.x);
        float sin2 = a2 * u.x * q, sinT = sqrt(sin2), cosT = sqrt((1.0 - u.x) * q);
        if (n == 1u) { cosT = 1; sinT = sin2 = 0; }
        float3 h = mul(float3(sinT * cos(phi), sinT * sin(phi), cosT), basis);
        float3 l = 2.0 * dot(N, h) * h - N;
        float noL = dot(N, l);
        if (noL <= 0.0) continue;
        // Mip from the solid angle each sample represents (Krivanek and Colbert 2008).
        float pdf = D_GGX(cosT, sin2, a2) * 0.25;
        float omegaS = 1.0 / (float(n) * max(pdf, 1e-5)), omegaP = 4.0 * PI / (6.0 * 128.0 * 128.0);
        float mip = n == 1u ? 0.0 : clamp(0.5 * log2(omegaS / omegaP) + 1.0, 0.0, 6.0);
        sum += TEXCUBE(pc.src).SampleLevel(SAMP(AE_SAMP_LINEAR_CLAMP), l, mip).rgb * noL;
        weight += noL;
    }
    RW2DARRAY(pc.dst)[id] = float4(sum / max(weight, 1e-4) * pc.scale, 1);
}

// Nine cosine-convolved SH coefficients from the 16 x 16 mip. One probe lights everything in view, so it has to
// describe the surroundings rather than what happens to be beside the camera: without the near-field weight a neon
// tube one metre away tints a whole lobby, and the street's ambient light pulses with every lamp the car passes.
[numthreads(1, 1, 1)]
void ShCS() {
    const uint res = 16;
    float3 c[9];
    [unroll] for (uint z = 0; z < 9; ++z) c[z] = 0;
    float total = 0;
    for (uint f = 0; f < 6; ++f)
        for (uint y = 0; y < res; ++y)
            for (uint x = 0; x < res; ++x) {
                float2 q = (float2(x, y) + 0.5) / float(res) * 2.0 - 1.0;
                float r2 = 1.0 + dot(q, q), w = 1.0 / (r2 * sqrt(r2));
                float3 d = normalize(CubeDir(f, q));
                float4 t = TEX2DARRAY(pc.src).Load(int4(x, y, f, 0));
                w *= max(t.a, 1e-3);
                float3 e = t.rgb * w;
                total += w;
                c[0] += e * 0.282095;
                c[1] += e * 0.488603 * d.y; c[2] += e * 0.488603 * d.z; c[3] += e * 0.488603 * d.x;
                c[4] += e * 1.092548 * d.x * d.y; c[5] += e * 1.092548 * d.y * d.z;
                c[6] += e * 0.315392 * (3.0 * d.z * d.z - 1.0);
                c[7] += e * 1.092548 * d.x * d.z; c[8] += e * 0.546274 * (d.x * d.x - d.y * d.y);
            }
    // Convolution with the clamped cosine divided by pi: 1, 2/3, 1/4.
    float norm = 4.0 * PI / total * pc.scale;
    for (uint i = 0; i < 9; ++i) RWBYTES(pc.dst).Store4(i * 16u, asuint(float4(c[i] * norm * (i == 0 ? 1.0 : (i < 4 ? 2.0 / 3.0 : 0.25)), 0)));
}
