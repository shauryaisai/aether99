// Participating media: shared by froxel injection, froxel application, reflections and particles.
#ifndef AETHER_FOG_HLSLI
#define AETHER_FOG_HLSLI
#include "common.hlsli"
#include "phase.hlsli"
#include "sky.hlsli"

// Slice distribution: z(t) = near + (far - near) * (e^(k t) - 1) / (e^k - 1), t in 0..1.
float FogSliceDepth(float t) {
    float k = gFrame.fogDepthExp;
    return gFrame.fogNear + (gFrame.fogFar - gFrame.fogNear) * (exp(k * t) - 1.0) / (exp(k) - 1.0);
}
float FogDepthSlice(float z) {
    float k = gFrame.fogDepthExp;
    float x = max(z - gFrame.fogNear, 0.0) / (gFrame.fogFar - gFrame.fogNear);
    return log(1.0 + x * (exp(k) - 1.0)) / k;
}

// Extinction (1/m): exponential ground haze plus a Gaussian smog inversion layer.
float FogBaseExtinction(float worldZ) {
    float haze = gFrame.fogDensity * exp(-max(worldZ - gFrame.fogBaseHeight, 0.0) * gFrame.fogHeightFalloff);
    float smog = gFrame.smogDensity * exp(-Sq((worldZ - gFrame.smogHeight) / gFrame.smogThickness));
    return haze + smog;
}
float FogExtinction(float3 posRel) {
    float3 w = WorldPos(posRel);
    float3 q = w * float3(0.045, 0.045, 0.09) + gFrame.windDir * gFrame.time * gFrame.windSpeed * 0.045;
    float n = ValueNoise3(q) * 0.65 + ValueNoise3(q * 2.7 + 5.1) * 0.35;
    return FogBaseExtinction(w.z) * lerp(0.45, 1.55, n);
}

// Transmittance between two camera-relative points, four-point quadrature on the smooth base density.
float FogTransmittance(float3 a, float3 b) {
    float len = length(b - a), od = 0;
    [unroll] for (int i = 0; i < 4; ++i) od += FogBaseExtinction(gFrame.cameraPos.z + lerp(a.z, b.z, (float(i) + 0.5) * 0.25));
    return exp(-od * 0.25 * len);
}

// Everything outside the froxel volume: beyond its far plane, and the reflected leg of planar rays.
float3 AnalyticFog(float3 colour, float3 a, float3 b) {
    if (!(gFrame.fogFlags & 4u)) return colour;
    float t = FogTransmittance(a, b);
    return colour * t + HorizonGlow(SafeNormalize(b - a)) * 0.55 * gFrame.fogAlbedo * (1.0 - t);
}

// Integrated froxel lookup. Slice i of the integrated volume holds the result at the FAR edge of slice i,
// so a surface at distribution coordinate t reads w = t - 0.5 / slices.
float4 SampleFog(float2 uv, float viewZ, float noise) {
    if (!(gFrame.fogFlags & 4u)) return float4(0, 0, 0, 1);
    float slices = float(gFrame.fogZ);
    float t = FogDepthSlice(viewZ) + (noise - 0.5) * gFrame.fogDither / slices;
    float4 f = TEX3D(gFrame.texFogIntegrated).SampleLevel(SAMP(AE_SAMP_LINEAR_CLAMP), float3(uv, t - 0.5 / slices), 0);
    // Fade to clear inside the first slice instead of clamping to its far edge.
    float first = saturate(t * slices);
    return lerp(float4(0, 0, 0, 1), f, first);
}

// Applies fog to an opaque or sky pixel. `radiance` is pre-exposed.
float3 ApplyFog(float3 radiance, float2 uv, float viewZ, float3 posRel, float2 noise) {
    if (!(gFrame.fogFlags & 4u)) return radiance;
    if (viewZ > gFrame.fogFar) {  // analytic height fog past the volume
        float3 edge = posRel * (gFrame.fogFar / viewZ);
        radiance = AnalyticFog(radiance / gFrame.preExposure, edge, posRel) * gFrame.preExposure;
    }
    float2 offs = (noise - 0.5) * gFrame.fogDither / float2(gFrame.fogX, gFrame.fogY);
    float4 f = SampleFog(uv + offs, min(viewZ, gFrame.fogFar), noise.x);
    return radiance * f.a + f.rgb;
}
#endif
