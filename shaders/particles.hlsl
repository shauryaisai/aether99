// Rain streaks, ground splashes and arc sparks. Positions are pure functions of (index, time), so there is
// no simulation state, no buffer and nothing to stream. Every streak is at least one pixel wide with its
// radiance scaled down to match, the same rule as neon tubes.
#include "lighting.hlsli"
#include "fog.hlsli"

struct ParticlePush { uint kind; uint count; float groundZ; float intensity; uint emitters; };
AE_PUSH(ParticlePush, pc);

struct PVs { float4 pos : SV_Position; float3 color : TEXCOORD0; float2 uv : TEXCOORD1; };

float3 Hash3(uint n) {  // PCG3D
    uint3 v = uint3(n, n ^ 0x9e3779b9u, n * 0x85ebca6bu) * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return float3(v) / 4294967296.0;
}

PVs Streak(float3 a, float3 b, float width, float3 radiance, uint corner) {
    static const float2 kQuad[6] = {float2(0, -1), float2(1, -1), float2(1, 1), float2(0, -1), float2(1, 1), float2(0, 1)};
    PVs o;
    o.pos = float4(0, 0, -1, 1);
    o.color = 0;
    o.uv = 0;
    float2 q = kQuad[corner];
    float4 ca = mul(gFrame.viewProjJit, float4(a, 1)), cb = mul(gFrame.viewProjJit, float4(b, 1));
    if (ca.w < 0.15 || cb.w < 0.15) return o;
    float2 sa = ca.xy / ca.w * gFrame.renderSize * 0.5, sb = cb.xy / cb.w * gFrame.renderSize * 0.5;
    float2 dir = sb - sa;
    float len = length(dir);
    dir = len > 1e-3 ? dir / len : float2(0, 1);
    float px = width / (ca.w * gFrame.tanHalfFov.y) * gFrame.renderSize.y * 0.5;
    float w = max(px, 1.0), l = max(len, 1.0);
    float4 c = q.x < 0.5 ? ca : cb;
    float2 s = (q.x < 0.5 ? sa - dir * 0.5 : sb + dir * 0.5) + float2(-dir.y, dir.x) * q.y * (w * 0.5 + 0.5);
    o.pos = float4(s / (gFrame.renderSize * 0.5) * c.w, c.z, c.w);
    o.uv = float2(q.x, q.y * (w * 0.5 + 0.5) / (w * 0.5));
    o.color = radiance * (px / w) * (len / l);
    return o;
}

float3 LocalLight(float3 p) {  // in-scattered light per unit density, from the froxel volume
    float4 clip = mul(gFrame.viewProj, float4(p, 1));
    float3 uvw = float3(clip.xy / clip.w * 0.5 + 0.5, FogDepthSlice(clip.w));
    float4 s = TEX3D(gFrame.texFogScatter).SampleLevel(SAMP(AE_SAMP_LINEAR_CLAMP), saturate(uvw), 0);
    float3 l = (gFrame.fogFlags & 4u) ? s.rgb / max(s.a * gFrame.fogAlbedo, 1e-4) : 0.0;
    return l + ShDiffuse(float3(0, 0, 1)) * gFrame.preExposure;
}

PVs MainVS(uint vid : SV_VertexID) {
    const uint i = vid / 6u, corner = vid % 6u;
    float3 h = Hash3(i + pc.kind * 100003u);
    float3 camVel = gFrame.cameraDelta / max(gFrame.deltaTime, 1e-3);
    if (pc.kind == 0u) {  // rain
        const float3 box = float3(26, 26, 18);
        float3 vel = gFrame.windDir * gFrame.windSpeed * 0.55 + float3(0, 0, -7.5 - 2.5 * h.z);
        float3 world = h * box + vel * gFrame.time;
        float3 rel = (frac((world - gFrame.cameraPos) / box) - 0.5) * box + gFrame.cameraFwd * float3(1, 1, 0.3) * 8.0;
        if (rel.z + gFrame.cameraPos.z < pc.groundZ) return Streak(0, 0, 0, 0, corner);
        // The searchlight is near vertical, so its cascade doubles as a rain-occlusion map under bridges.
        float viewZ = dot(rel, gFrame.cameraFwd);
        float open = viewZ > 0.0 ? SunShadow(rel, float3(0, 0, 1), viewZ, 0.5, 1u) : 1.0;
        float3 streak = (vel - camVel) * (1.0 / 55.0);
        float3 l = LocalLight(rel) * open * pc.intensity;
        // Drops refract whatever is behind and beside them; 0.35 is the mean of that lens over a streak.
        return Streak(rel, rel - streak, 0.0014, l * 0.35, corner);
    }
    if (pc.kind == 1u) {  // splashes on the ground plane
        float period = 0.32 + 0.3 * h.z, t = gFrame.time / period + h.x * 17.0, life = frac(t);
        float3 k = Hash3(i * 7u + uint(int(floor(t))) * 13u);
        const float2 box = float2(18, 18);
        float2 xy = (frac((k.xy * box - gFrame.cameraPos.xy) / box) - 0.5) * box + gFrame.cameraFwd.xy * 6.0;
        float3 base = float3(xy, pc.groundZ - gFrame.cameraPos.z);
        float viewZ = dot(base, gFrame.cameraFwd);
        float open = viewZ > 0.0 ? SunShadow(base + float3(0, 0, 0.1), float3(0, 0, 1), viewZ, 0.5, 1u) : 0.0;
        float a = k.z * 40.0;
        float3 v0 = float3(cos(a) * 0.35, sin(a) * 0.35, 1.1 + 0.6 * h.y);
        float s = life * 0.18;
        float3 p0 = base + v0 * s + float3(0, 0, -4.9 * s * s), p1 = p0 + (v0 + float3(0, 0, -9.8 * s)) * 0.012;
        return Streak(p0, p1, 0.0022, LocalLight(base + float3(0, 0, 0.2)) * 0.5 * (1.0 - life) * open * pc.intensity, corner);
    }
    // Arc sparks: ballistic, cooling from blue-white to orange.
    float4 e = AE_BUF(bufFloat4, pc.emitters)[i / 40u];
    float period = 1.3 + 1.7 * frac(e.w * 7.31), t = gFrame.time / period + e.w * 13.0;
    float burst = floor(t), life = frac(t) * period;
    float3 k = Hash3((i + 1u) * 31u + uint(int(burst)) * 977u);
    float lifeMax = 0.25 + 0.65 * k.z;
    if (life > lifeMax || Hash11(burst * 3.7 + e.w * 100.0) > 0.7) return Streak(0, 0, 0, 0, corner);
    float az = k.x * 6.2831853, el = (k.y - 0.35) * 1.6, sp = 2.0 + 4.5 * k.z;
    float3 v0 = float3(cos(az) * cos(el), sin(az) * cos(el), sin(el)) * sp;
    float3 p = e.xyz + v0 * life + float3(0, 0, -4.9 * life * life), v = v0 + float3(0, 0, -9.8 * life);
    float cool = life / lifeMax;
    float3 hot = lerp(float3(0.75, 0.86, 1.0), float3(1.0, 0.42, 0.08), saturate(cool * 2.2));
    return Streak(p, p - v * 0.012, 0.004, hot * pc.intensity * Sq(1.0 - cool) * gFrame.preExposure, corner);
}

float4 MainPS(PVs i) : SV_Target0 {
    float edge = saturate(1.0 - abs(i.uv.y)) * 1.6;
    float3 c = i.color * min(edge, 1.0);
    float4 f = SampleFog(i.pos.xy * gFrame.invRenderSize, min(i.pos.w, gFrame.fogFar), 0.5);
    return float4(c * f.a, 0.55 * min(edge, 1.0));  // alpha: tells TAA to stop averaging the streak away
}
