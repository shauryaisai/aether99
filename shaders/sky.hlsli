// Night sky over the city: zenith glow, light-polluted horizon, cloud deck lit from below and the orbital
// ring. A pure function of direction, so the main view, reflections and the probe always agree.
#ifndef AETHER_SKY_HLSLI
#define AETHER_SKY_HLSLI
#include "common.hlsli"

float3 HorizonGlow(float3 d) {  // also the far-field colour of the analytic fog
    float a = atan2(d.y, d.x);
    float3 warm = float3(1.00, 0.46, 0.30), cool = float3(0.26, 0.62, 0.95), rose = float3(0.95, 0.24, 0.52);
    float3 c = lerp(warm, cool, 0.5 + 0.5 * sin(a * 2.0 + 0.6));
    c = lerp(c, rose, 0.45 * saturate(sin(a * 3.0 - 1.1)));
    return c * gFrame.skyNits * 2.6;
}

float3 SkyRadiance(float3 d, bool detail) {
    float up = max(d.z, 0.0);
    float3 glow = HorizonGlow(d);
    float3 c = float3(0.30, 0.46, 0.85) * gFrame.skyNits * (0.30 + 0.25 * up);
    c += glow * (0.85 * exp(-up * 7.0) + 0.20 * exp(-up * 2.2));
    if (d.z > 0.02 && gFrame.cloudCover > 0.0) {
        float2 p = d.xy / (d.z + 0.16) * 2.1 + gFrame.windDir.xy * gFrame.time * 0.004 + gFrame.cameraPos.xy * 0.00035;
        float n = Fbm(p + 0.6 * ValueNoise(p * 0.7), detail ? 5 : 3);
        float cover = smoothstep(0.78 - 0.62 * gFrame.cloudCover, 0.98 - 0.35 * gFrame.cloudCover, n + 0.12);
        float under = detail ? Fbm(p * 2.3 + 9.0, 3) : 0.5;
        float3 lit = (glow * 0.55 + gFrame.skyNits * float3(0.8, 0.55, 0.65)) * (0.35 + 0.9 * under) * (0.45 + 0.55 * exp(-up * 1.6));
        c = lerp(c, lit, cover * smoothstep(0.02, 0.18, d.z));
        c *= 1.0;
    }
    // Orbital ring: a hairline arc with lit stations, hidden by cloud.
    float3 ringN = normalize(float3(0.42, -0.31, 0.62));
    float off = abs(dot(d, ringN) - 0.16);
    if (d.z > 0.0 && off < 0.01) {
        float t = atan2(dot(d, normalize(cross(ringN, float3(0, 0, 1)))), dot(d, normalize(cross(ringN, cross(ringN, float3(0, 0, 1))))));
        float station = smoothstep(0.93, 1.0, cos(t * 90.0));
        float line_ = smoothstep(0.0022, 0.0009, off);
        c += (1.0 - 0.85 * gFrame.cloudCover) * line_ * (2.0 + 16.0 * station) * float3(0.75, 0.88, 1.0) * smoothstep(0.0, 0.25, d.z) * gFrame.skyNits * 2.0;
    }
    if (d.z < 0.0) c = lerp(c, glow * 0.12, saturate(-d.z * 9.0));  // below the horizon: dark city floor
    return c;
}
#endif
