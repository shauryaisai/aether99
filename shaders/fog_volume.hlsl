// Froxel volumetrics in three passes:
//   InjectCS    density and in-scattered light per froxel, shadow-mapped searchlights and headlights included
//   TemporalCS  reprojects last frame's volume and clamps it to the current 7-tap neighbourhood
//   IntegrateCS front-to-back, energy-conserving integration (Hillaire 2015)
#include "lighting.hlsli"
#include "fog.hlsli"

struct FogPush { uint src; uint history; uint dst; uint pad; };
AE_PUSH(FogPush, pc);

// The part of t0..t1 that lies inside a spot cone; empty when x >= y. Without it a sample flips between lit and
// unlit as the jitter carries it across the edge of a street lamp's cone.
float2 ClipToCone(float3 lamp, float3 axis, float cosOuter, float3 dir, float t0, float t1) {
    if (cosOuter <= 0.0) return float2(t0, t1);
    float m = dot(dir, axis), pd = dot(lamp, axis), c2 = cosOuter * cosOuter;
    float A = m * m - c2, B = c2 * dot(lamp, dir) - m * pd, C = pd * pd - c2 * dot(lamp, lamp);
    if (abs(A) < 1e-5) A = A < 0.0 ? -1e-5 : 1e-5;
    float disc = B * B - A * C;
    if (disc <= 0.0) return float2(1, 0);
    float s = sqrt(disc), r1 = (-B - s) / A, r2 = (-B + s) / A, lo = min(r1, r2), hi = max(r1, r2);
    if (A < 0.0) return m * 0.5 * (lo + hi) > pd ? float2(max(t0, lo), min(t1, hi)) : float2(1, 0);  // crosses it sideways
    return m > 0.0 ? float2(max(t0, hi), t1) : float2(t0, min(t1, lo));                                // runs along it
}

// In-scattered light of one lamp, averaged over the ray segment t0..t1 of a froxel; shadow is left out. In the
// equiangular variable (Kulla and Fajardo 2012) the 1 / d^2 peak cancels and the rest is smooth, so four fixed
// points are enough. Point-sampling instead makes the froxel holding a street lamp jump by a factor of several
// hundred with the jitter: a slice is metres thick, the lamp's core is centimetres wide, and fog scatters 50 times
// more light forward (in front of the lamp) than back. No history filter can hide that.
// `mid` returns a point that lights the segment, for the shadow lookup.
float LampInScatter(GpuLight l, float size2, float3 dir, float t0, float t1, float xi, out float mid) {
    mid = t0;
    float2 seg = l.type == AE_LIGHT_SPOT ? ClipToCone(l.position, l.dir, l.cosOuter, dir, t0, t1) : float2(t0, t1);
    if (seg.x >= seg.y) return 0;
    float area = l.type == AE_LIGHT_RECT ? 4.0 * length(l.axisU) * length(l.axisV) : 0.0;
    float along = dot(l.position, dir), h = sqrt(max(dot(l.position, l.position) - along * along, 0.0) + size2 + area / PI);
    float a = atan((seg.x - along) / h), b = atan((seg.y - along) / h), sum = 0;
    mid = clamp(along + h * tan(lerp(a, b, xi)), seg.x, seg.y);
    uint n = b - a > 0.35 ? 4u : 1u;
    for (uint i = 0; i < n; ++i) {
        float3 to = l.position - dir * (along + h * tan(lerp(a, b, (float(i) + 0.5) / float(n))));
        float d2 = dot(to, to);
        float3 L = to * rsqrt(max(d2, 1e-6));
        float w = RangeWindow(min(d2, l.range * l.range), l.range) * PhaseDual(dot(L, dir), gFrame.phaseG1, gFrame.phaseG2, gFrame.phaseBlend);
        if (l.type == AE_LIGHT_SPOT) w *= Sq(saturate((dot(-L, l.dir) - l.cosOuter) / max(l.cosInner - l.cosOuter, 1e-3)));
        else if (l.type == AE_LIGHT_RECT) w *= area * saturate(-dot(L, l.dir));
        sum += w;
    }
    return sum / float(n) * (b - a) / (h * (t1 - t0));
}

float3 FroxelPos(float3 cell) {
    float3 dim = float3(gFrame.fogX, gFrame.fogY, gFrame.fogZ);
    float2 uv = cell.xy / dim.xy;
    // Rays from the unjittered camera: the volume has its own jitter, TAA's would only add noise.
    float3 ray = ViewRay(uv + gFrame.jitter * 0.5);
    return ray * FogSliceDepth(cell.z / dim.z);
}

[numthreads(4, 4, 4)]
void InjectCS(uint3 id : SV_DispatchThreadID) {
    uint3 dim = uint3(gFrame.fogX, gFrame.fogY, gFrame.fogZ);
    if (any(id >= dim)) return;
    float3 cell = float3(id) + 0.5 + gFrame.fogJitter;
    float3 p = FroxelPos(cell);
    float2 uv = cell.xy / float2(dim.xy);
    float viewZ = dot(p, gFrame.cameraFwd);
    float3 dir = normalize(p);
    float cellSize = 2.0 * viewZ * gFrame.tanHalfFov.y / float(dim.y);

    float extinction = FogExtinction(p);
    for (uint i = 0; i < gFrame.fogVolumeCount; ++i) {  // steam vents
        GpuFogVolume v = AE_BUF(bufFogVolumes, gFrame.bufFogVolumes)[i];
        float3 d = p - v.position;
        float up = d.z / v.height;
        if (up < -0.05 || up > 1.0) continue;
        float r = v.radius * (0.35 + 1.1 * saturate(up)) + 0.5 * cellSize;
        d.xy -= gFrame.windDir.xy * gFrame.windSpeed * 0.25 * up * up * v.height * 0.3;
        float puff = ValueNoise3(float3(d.xy * 0.9, d.z * 0.55 - gFrame.time * 1.6));
        extinction += v.density * saturate(1.0 - dot(d.xy, d.xy) / (r * r)) * (1.0 - up) * smoothstep(0.25, 0.75, puff) * 2.0;
    }

    // Isotropic ambient. The probe sees the open street; air near walls and under decks gets less.
    float3 S = (ShDiffuse(float3(0, 0, 1)) + ShDiffuse(float3(0, 0, -1))) * 0.5 * 0.65;
    if (gFrame.sunLux > 0.0) {
        float beam = BeamMask(p);
        if (beam > 1e-4)
            S += gFrame.sunColor * gFrame.sunLux * beam * SunShadow(p, gFrame.sunDir, viewZ, 0.5, 1u) *
                 PhaseDual(dot(gFrame.sunDir, dir), gFrame.phaseG1, gFrame.phaseG2, gFrame.phaseBlend);
    }
    // The segment ignores the depth jitter, which only picks where along it the shadow map is read.
    float rayLen = length(p) / max(viewZ, 1e-3);
    float t0 = (id.z ? FogSliceDepth(float(id.z) / float(dim.z)) : 0.0) * rayLen, t1 = FogSliceDepth(float(id.z + 1u) / float(dim.z)) * rayLen;
    uint at = ClusterOffset(uv, viewZ);
    for (uint w = 0; w < AE_LIGHT_WORDS; ++w) {
        uint bits = BYTES(gFrame.bufClusters).Load(at + w * 4u);
        while (bits) {
            uint b = firstbitlow(bits);
            bits &= bits - 1u;
            GpuLight l = AE_BUF(bufLights, gFrame.bufLights)[w * 32u + b];
            if (!(l.flags & AE_LF_FOG)) continue;
            float t, e = LampInScatter(l, Sq(0.7 * cellSize) + 0.05, dir, t0, t1, gFrame.fogJitter.z + 0.5, t);
            if (e <= 0.0) continue;
            if (l.shadowIndex != AE_INVALID) {
                float3 x = dir * t, to = l.position - x;
                float d = max(length(to), 1e-3);
                e *= SpotShadow(l.shadowIndex, x, to / d, to / d, d, 0.5, 1u);
            }
            S += l.color * e * l.fogScale;
        }
    }
    RW3D(pc.dst)[id] = float4(min(S * gFrame.fogAlbedo * extinction * gFrame.preExposure, 60000.0), extinction);
}

[numthreads(4, 4, 4)]
void TemporalCS(uint3 id : SV_DispatchThreadID) {
    uint3 dim = uint3(gFrame.fogX, gFrame.fogY, gFrame.fogZ);
    if (any(id >= dim)) return;
    Texture3D<float4> cur = TEX3D(pc.src);
    float4 c = cur.Load(int4(id, 0));
    if (!(gFrame.fogFlags & 1u)) { RW3D(pc.dst)[id] = c; return; }
    float3 p = FroxelPos(float3(id) + 0.5);
    float4 clip = mul(gFrame.prevViewProj, float4(p, 1));
    float3 uvw = float3(clip.xy / clip.w * 0.5 + 0.5, FogDepthSlice(clip.w));
    if (clip.w <= gFrame.fogNear * 0.5 || any(uvw < 0.0) || any(uvw > 1.0)) { RW3D(pc.dst)[id] = c; return; }
    float4 h = TEX3D(pc.history).SampleLevel(SAMP(AE_SAMP_LINEAR_CLAMP), uvw, 0);
    h.rgb *= gFrame.preExposure / gFrame.prevPreExposure;
    float a = gFrame.fogHistory;
    if (gFrame.fogFlags & 2u) {
        // Clamp to the neighbourhood: a headlight that has left a froxel cannot leave its light behind.
        float4 lo = c, hi = c, sum = c, sum2 = c * c;
        static const int3 k[6] = {int3(1, 0, 0), int3(-1, 0, 0), int3(0, 1, 0), int3(0, -1, 0), int3(0, 0, 1), int3(0, 0, -1)};
        [unroll] for (int i = 0; i < 6; ++i) {
            float4 n = cur.Load(int4(clamp(int3(id) + k[i], 0, int3(dim) - 1), 0));
            lo = min(lo, n); hi = max(hi, n); sum += n; sum2 += n * n;
        }
        // The jitter moves a sample by half a cell, which one standard deviation of the block covers; the full
        // min-max range next to a neon sign would be wide enough to hide a lamp that has gone out.
        float4 mean = sum / 7.0, dev = 0.6 * sqrt(max(sum2 / 7.0 - mean * mean, 0.0)), slack = 0.04 * mean;
        float4 kept = clamp(h, max(lo, mean - dev) - slack, min(hi, mean + dev) + slack);
        // A history far outside the neighbourhood is another lighting state (a lamp switched off, a beam moved on).
        // Clamping alone would leave the slack behind as a dim afterglow that decays over half a second.
        a *= 1.0 - smoothstep(0.08, 0.35, Luma(abs(h.rgb - kept.rgb)) / max(Luma(mean.rgb), 1e-6));
        h = kept;
    }
    RW3D(pc.dst)[id] = max(lerp(c, h, a), 0.0);
}

[numthreads(8, 8, 1)]
void IntegrateCS(uint3 id : SV_DispatchThreadID) {
    uint3 dim = uint3(gFrame.fogX, gFrame.fogY, gFrame.fogZ);
    if (any(id.xy >= dim.xy)) return;
    float2 uv = (float2(id.xy) + 0.5) / float2(dim.xy);
    float rayLen = length(ViewRay(uv + gFrame.jitter * 0.5));  // metres travelled per metre of view depth
    Texture3D<float4> src = TEX3D(pc.src);
    float3 L = 0;
    float T = 1, prev = 0;
    for (uint z = 0; z < dim.z; ++z) {
        float4 s = src.Load(int4(id.xy, z, 0));
        float far = FogSliceDepth(float(z + 1u) / float(dim.z));
        float ds = (far - prev) * rayLen;
        prev = far;
        float ext = max(s.a, 1e-6), Ts = exp(-ext * ds);
        L += T * s.rgb * (1.0 - Ts) / ext;  // analytic integral of constant S over the slice
        T *= Ts;
        RW3D(pc.dst)[uint3(id.xy, z)] = float4(L, T);
    }
}
