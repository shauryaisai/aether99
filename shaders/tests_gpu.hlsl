// GPU unit tests. Runs the shipping BRDF, wetness, phase, instance and fog functions on known inputs and
// returns the numbers to the CPU, which owns the pass criteria (tests/test_gpu.cpp).
#include "instance.hlsli"
#include "brdf.hlsli"
#include "wetness.hlsli"
#include "phase.hlsli"
#include "fog.hlsli"
#include "lighting.hlsli"
#include "materials.hlsli"

struct TestPush { uint dst; uint count; uint src; uint pad; };
AE_PUSH(TestPush, pc);
void Out(uint i, float4 v) { RWBYTES(pc.dst).Store4(i * 16u, asuint(v)); }

float2 Hammersley(uint i, uint n) { return float2((float(i) + 0.5) / float(n), float(reversebits(i)) * 2.3283064365386963e-10); }

// White furnace: a white metal in a uniform white environment must return 1 whatever its roughness.
// x = single scattering, y = with the multi-scatter term, z = split-sum fit used for image-based light.
[numthreads(1, 1, 1)]
void FurnaceCS(uint3 id : SV_DispatchThreadID) {
    float rough = lerp(0.1, 1.0, float(id.x % 10u) / 9.0), NoV = lerp(0.15, 1.0, float(id.x / 10u) / 4.0);
    float3 V = float3(sqrt(1.0 - NoV * NoV), 0, NoV);
    float a = rough * rough, a2 = a * a;
    float single = 0;
    const uint n = 4096;
    for (uint i = 0; i < n; ++i) {
        float2 u = Hammersley(i, n);
        float phi = 6.2831853 * u.y, q = 1.0 / (1.0 + (a2 - 1.0) * u.x), c = sqrt((1.0 - u.x) * q), s = sqrt(a2 * u.x * q);
        float3 H = float3(s * cos(phi), s * sin(phi), c), L = 2.0 * dot(V, H) * H - V;
        if (L.z <= 0.0) continue;
        float VoH = saturate(dot(V, H));
        // SpecularLobe already contains NoL; divide by the GGX sampling pdf D * NoH / (4 VoH).
        float pdf = D_GGX(c, s * s, a2) * c / (4.0 * VoH);
        single += SpecularLobe(1.0, rough, float3(0, 0, 1), V, L, NoV).x / pdf;
    }
    single /= float(n);
    float2 ab = EnvBrdf(rough, NoV);
    Out(id.x, float4(single, single * MultiScatter(1.0, rough, NoV).x, ab.x + ab.y, rough));
}

// Phase functions integrate to one over the sphere. x = dual lobe, y = forward / backward ratio.
[numthreads(1, 1, 1)]
void PhaseCS(uint3 id : SV_DispatchThreadID) {
    float g = float(id.x) * 0.1;
    float sum = 0;
    const uint n = 8192;
    for (uint i = 0; i < n; ++i) sum += PhaseDual(-1.0 + 2.0 * (float(i) + 0.5) / float(n), g, -0.18, 0.78);
    Out(id.x, float4(sum * 4.0 * PI / float(n), PhaseDual(1, g, -0.18, 0.78) / PhaseDual(-1, g, -0.18, 0.78), g, 0));
}

// Wet surface model. Per input albedo: x = wet albedo, y = roughness in a full puddle, z = F0 in a full
// puddle, w = F0 of a submerged dielectric.
[numthreads(1, 1, 1)]
void WetCS(uint3 id : SV_DispatchThreadID) {
    float albedo = 0.02 + 0.96 * float(id.x) / float(pc.count - 1u);
    Surface s;
    s.baseColor = albedo; s.roughness = 0.85; s.metallic = 0; s.f0 = 0.04; s.ao = 1; s.coat = 0; s.coatRoughness = 0.1;
    s.N = normalize(float3(0.3, 0.1, 1)); s.emissive = 0;
    WetInput w;
    w.film = 1; w.puddle = 1; w.porosity = 0.9; w.ripple = float3(0, 0, 1); w.rippleVariance = 0;
    ApplyWetness(s, w);
    Out(id.x, float4(s.baseColor.x, s.roughness, s.f0, SubmergedF0(0.04)));
}

// Mirror limit of an area highlight: a smooth surface facing a small sphere light must reflect F * L.
[numthreads(1, 1, 1)]
void MirrorCS(uint3 id : SV_DispatchThreadID) {
    GpuLight l = (GpuLight)0;
    l.position = float3(0, 0, 4.0 + float(id.x) * 2.0);
    l.range = 1e4;
    l.type = AE_LIGHT_POINT;
    l.sourceRadius = 0.5;
    const float L0 = 100.0;                       // source radiance
    l.color = L0 * PI * Sq(l.sourceRadius);       // intensity of a uniform sphere
    Surface s;
    s.baseColor = 0; s.roughness = 0.03; s.metallic = 0; s.f0 = 0.04; s.ao = 1; s.coat = 0; s.coatRoughness = 0.1; s.N = float3(0, 0, 1); s.emissive = 0;
    LightSample ls;
    float3 L;
    float d;
    SampleLight(l, 0, s.N, float3(0, 0, 1), ls, L, d);
    Out(id.x, float4(EvaluateLight(s, float3(0, 0, 1), 1.0, MultiScatter(SpecularColor(s), s.roughness, 1.0), ls).x / (0.04 * L0), ls.sinAlpha, 0, 0));
}

// Rectangle irradiance against brute-force integration. x = analytic, y = reference.
[numthreads(1, 1, 1)]
void RectCS(uint3 id : SV_DispatchThreadID) {
    float3 h = float3(Hash11(float(id.x) + 0.5), Hash11(float(id.x) * 1.7 + 3.1), Hash11(float(id.x) * 2.3 + 7.7));
    GpuLight l = (GpuLight)0;
    l.type = AE_LIGHT_RECT;
    l.position = float3(h.x * 6.0 - 3.0, h.y * 6.0 - 3.0, 2.5 + 4.0 * h.z);
    l.dir = normalize(-l.position + float3(h.z - 0.5, h.x - 0.5, 0) * 2.0);
    float3 up = normalize(cross(l.dir, float3(0, 1, 0.1)));
    l.axisU = up * (0.4 + h.y); l.axisV = cross(up, l.dir) * (0.6 + 2.0 * h.x);
    l.range = 1e5;
    l.color = 1;
    LightSample ls;
    float3 L;
    float d;
    bool ok = SampleLight(l, 0, float3(0, 0, 1), float3(0, 0, 1), ls, L, d);
    float ref = 0;
    const uint n = 64;
    for (uint y = 0; y < n; ++y)
        for (uint x = 0; x < n; ++x) {
            float3 q = l.position + l.axisU * ((float(x) + 0.5) / float(n) * 2.0 - 1.0) + l.axisV * ((float(y) + 0.5) / float(n) * 2.0 - 1.0);
            float r2 = dot(q, q);
            float3 w = q / sqrt(r2);
            ref += saturate(w.z) * saturate(-dot(w, l.dir)) / r2;
        }
    ref *= 4.0 * length(l.axisU) * length(l.axisV) / float(n * n);
    Out(id.x, float4(ok ? ls.radiance.x * ls.noL : 0.0, ref, 0, 0));
}

// Fog slice mapping round trip, and transmittance through a homogeneous layer (Beer-Lambert).
[numthreads(1, 1, 1)]
void FogCS(uint3 id : SV_DispatchThreadID) {
    float t = (float(id.x) + 0.5) / float(pc.count);
    float z = FogSliceDepth(t);
    Out(id.x, float4(t, FogDepthSlice(z), z, FogTransmittance(0, float3(0, z, 0))));
}

// Instance decoding: rotated basis and animated position, compared with the CPU packer.
[numthreads(1, 1, 1)]
void DecodeCS(uint3 id : SV_DispatchThreadID) {
    GpuInstance inst = AE_BUF(bufInstances, pc.src)[id.x];
    float4 q = UnpackQuat(inst.rotation);
    float3 v = RotateQ(q, float3(0.3, -0.5, 0.8));
    Out(id.x * 2u, float4(v, InstEmissive(inst)));
    Out(id.x * 2u + 1u, float4(f16tof32(inst.scaleXY), f16tof32(inst.scaleXY >> 16), f16tof32(inst.scaleZArch), float(inst.scaleZArch >> 16)));
}

// Interior mapping must stay bounded for rays that lie in the plane of a wall, from either side. A clamp that
// loses the sign sends the hit distance negative and the depth falloff to infinity: one white pixel column.
[numthreads(1, 1, 1)]
void InteriorCS(uint3 id : SV_DispatchThreadID) {
    static const float kEps[8] = {-2e-4, -5e-5, -1e-6, 0.0, 1e-6, 5e-5, 2e-4, 0.3};
    float3 d = normalize(float3(kEps[id.x & 7u], kEps[(id.x >> 3u) & 7u], 1.0));
    float3 a = Interior(float2(1.1, 1.3), d, float3(3.1, 3.5, 5.0), 0.37, 1.0);
    float3 b = ShopInterior(float2(1.1, 1.3), d, float2(4.2, 3.2), 0.37, 1.0, float3(1.0, 0.2, 0.4), 0.01);
    Out(id.x, float4(Max3(a), Max3(b), min(a.x, min(a.y, a.z)), min(b.x, min(b.y, b.z))));
}
