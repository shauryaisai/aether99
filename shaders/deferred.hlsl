// Full-screen lighting. Resolves the reflection hierarchy (planar, then screen space, then probe) with one
// blend, evaluates clustered lights, and applies fog. Output is pre-exposed scene radiance.
#include "lighting.hlsli"
#include "fog.hlsli"
#include "wetness.hlsli"

struct DeferredPush {
    uint base, normal, material, emissive, depth;
    uint ao, ssr, dst;
};
AE_PUSH(DeferredPush, pc);

// Weight 0..1 of the mirror image at this pixel, and its colour.
float4 SamplePlanar(float3 p, float3 V, float3 N, float roughness, float viewZ, float noise) {
    float4 best = 0;
    for (uint i = 0; i < gFrame.planeCount; ++i) {
        GpuPlane pl = AE_BUF(bufPlanes, gFrame.bufPlanes)[i];
        if (pl.slice == AE_INVALID || pl.strength <= 0.0) continue;
        float h = dot(pl.plane, float4(p, 1));
        float3 q = p - pl.center;
        float2 inside = float2(pl.halfU - abs(dot(q, pl.axisU)), pl.halfV - abs(dot(q, pl.axisV)));
        float align = dot(N, pl.plane.xyz);
        float w = pl.strength;
        w *= 1.0 - saturate((abs(h) - 0.03) / 0.09);                                   // height above the mirror
        w *= saturate(min(inside.x, inside.y) / max(pl.boundsFade, 1e-3) + 1.0);       // authored bounds
        w *= 1.0 - smoothstep(pl.roughnessCutoff * 0.65, pl.roughnessCutoff, roughness);
        w *= saturate((gFrame.planarMaxDistance - viewZ) / max(gFrame.planarDistanceFade, 1e-3));
        w *= smoothstep(0.80, 0.93, align);
        if (w <= best.a) continue;

        // Ripples: bend the reflected ray, walk to the distance stored in the mirror image and project that
        // point. For a flat normal this lands on the pixel's own UV whatever the distance is.
        float3 n = normalize(lerp(pl.plane.xyz, N, gFrame.planarDistort));
        float3 R = reflect(-V, n);
        R = normalize(R + pl.plane.xyz * max(0.02 - dot(R, pl.plane.xyz), 0.0));
        float3 base = p - pl.plane.xyz * h;
        float4 c = mul(pl.reflViewProj, float4(base, 1));
        float2 uv0 = c.xy / c.w * 0.5 + 0.5;
        float hit = TEX2DARRAY(gFrame.texPlanar).SampleLevel(SAMP(AE_SAMP_LINEAR_CLAMP), float3(saturate(uv0) * pl.uvScale, pl.slice), 2.0).a;
        float walk = min(hit, 60.0);
        c = mul(pl.reflViewProj, float4(base + R * walk, 1));
        if (c.w <= 0.0) continue;
        float2 uv = c.xy / c.w * 0.5 + 0.5;
        // The target carries a guard band; the fade lives inside it, so on-screen pixels keep full weight.
        float2 border = min(uv, 1.0 - uv);
        w *= gFrame.planarEdgeFade > 0.0 ? saturate(min(border.x, border.y) / (pl.guard * 0.5)) : step(0.0, min(border.x, border.y));
        if (w <= best.a) continue;
        // Blur grows with roughness and with hit distance, so contacts stay sharp. Tilting a facet by d in the
        // plane of incidence moves the ray by 2d, sideways only by 2d * NoV: at grazing angles the lobe is a
        // tall streak. The mip covers the narrow axis, taps along the mirrored vertical cover the long one.
        float px = roughness * roughness * 1.2 * walk / (walk + viewZ) / gFrame.tanHalfFov.y * 0.5 * gFrame.renderSize.y * gFrame.planarBlur * pl.resScale;
        float narrow = px * clamp(dot(V, pl.plane.xyz) * 1.5, 0.12, 1.0);
        float mip = clamp(log2(max(max(narrow, px * 0.22), 1.0)), 0.0, gFrame.planarMips - 1.0);
        float2 texel = gFrame.invRenderSize / max(pl.resScale, 0.05), lim = 0.5 * exp2(ceil(mip)) * texel;
        float4 up = mul(pl.reflViewProj, float4(base + R * walk + pl.plane.xyz * (0.01 * (walk + viewZ)), 1));
        float2 axis = (up.xy / up.w * 0.5 + 0.5 - uv) * gFrame.renderSize;
        axis = axis / max(length(axis), 1e-4) * px * texel;
        float3 sum = 0;
        float total = 0;
        const int reach = px < 1.5 ? 0 : 3;
        for (int k = -reach; k <= reach; ++k) {
            float o = (float(k) + (reach ? noise - 0.5 : 0.0)) / 3.5, g = exp(-2.0 * o * o);
            float2 at = clamp(uv + axis * o, lim, 1.0 - lim);
            sum += TEX2DARRAY(gFrame.texPlanar).SampleLevel(SAMP(AE_SAMP_LINEAR_CLAMP), float3(at * pl.uvScale, pl.slice), mip).rgb * g;
            total += g;
        }
        best = float4(sum / total, w);
    }
    return best;
}

// Joint bilateral upsample from half resolution, guided by view depth.
float4 UpsampleHalf(uint tex, float2 pixel, float viewZ, uint2 phase) {
    float2 st = (pixel - 0.5 - float2(phase)) * 0.5;  // phase: which of the four pixels each texel was traced for
    int2 b = int2(floor(st));
    float2 f = st - float2(b);
    int2 lim = int2((uint2(gFrame.renderSize) + 1u) / 2u) - 1;
    float4 sum = 0;
    float weight = 0;
    [unroll] for (int i = 0; i < 4; ++i) {
        int2 o = int2(i & 1, i >> 1);
        int2 q = clamp(b + o, 0, lim);
        float z = TEX2D(pc.ao).Load(int3(q, 0)).y;
        float w = (o.x ? f.x : 1.0 - f.x) * (o.y ? f.y : 1.0 - f.y) + 1e-3;
        w *= exp(-abs(z - viewZ) / (0.03 * viewZ + 0.03)) + 1e-5;
        sum += TEX2D(tex).Load(int3(q, 0)) * w;
        weight += w;
    }
    return sum / weight;
}

[numthreads(8, 8, 1)]
void MainCS(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gFrame.renderSize))) return;
    const int3 px = int3(id.xy, 0);
    float2 pixel = float2(id.xy) + 0.5, uv = pixel * gFrame.invRenderSize;
    float ndcZ = TEX2D(pc.depth).Load(px).x;
    float noise = BlueNoise(id.xy, gFrame.frameIndex), noise2 = BlueNoise(id.xy + uint2(23, 41), gFrame.frameIndex + 17u);

    if (ndcZ <= 0.0) {
        float3 ray = normalize(ViewRay(uv));
        float viewZ = 1500.0 * dot(ray, gFrame.cameraFwd);
        float3 c = SkyRadiance(ray, true) * gFrame.preExposure;
        c = ApplyFog(c, uv, viewZ, ray * 1500.0, float2(noise, noise2));
        RW2D(pc.dst)[id.xy] = float4(c, 0);
        return;
    }
    float3 p = PosFromDepth(uv, ndcZ), V = normalize(-p);
    float viewZ = LinearDepth(ndcZ);
    float4 g0 = TEX2D(pc.base).Load(px), g1 = TEX2D(pc.normal).Load(px), g2 = TEX2D(pc.material).Load(px);
    Surface s;
    s.baseColor = g0.rgb;
    s.N = DecodeNormal10(g1.xy);
    s.roughness = g1.z;
    s.metallic = g2.x;
    s.f0 = 0.16 * g2.y * g2.y;
    s.ao = g2.z;
    s.coat = g2.w;
    s.coatRoughness = 0.08;
    s.emissive = 0;
    float NoV = max(abs(dot(s.N, V)), 1e-3);
    float3 R = reflect(-V, s.N);

    float ssao = UpsampleHalf(pc.ao, pixel, viewZ, 0).x;
    float ao = min(s.ao, ssao);
    // Specular occlusion from ambient occlusion (Lagarde 2014).
    float specOcc = saturate(pow(NoV + ao, exp2(-16.0 * s.roughness - 1.0)) - 1.0 + ao);

    // Reflection hierarchy. Weights always sum to one, so losing a source never darkens the image.
    float specRough = s.coat > 0.3 ? min(s.roughness, s.coatRoughness) : s.roughness;
    float4 planar = SamplePlanar(p, V, s.N, specRough, viewZ, noise2);
    float4 ssr = SsrExpand(UpsampleHalf(pc.ssr, pixel, viewZ, HalfResOffset()));
    float3 probe = (gFrame.reflectionFlags & 2u) ? ProbeSpecular(p, R, s.roughness) * specOcc : 0.0;
    float3 env = planar.rgb * planar.a + (1.0 - planar.a) * (ssr.rgb + (1.0 - ssr.a) * probe);
    // Emitters already visible in the mirror or on screen must not add an analytic highlight as well.
    float covered = 1.0 - (1.0 - planar.a) * (1.0 - ssr.a * (1.0 - smoothstep(0.12, 0.4, s.roughness)));

    float3 f0 = SpecularColor(s), diffuse = DiffuseColor(s);
    float2 ab = EnvBrdf(max(s.roughness, kMinRoughness), NoV);
    float3 multiScatter = MultiScatter(f0, max(s.roughness, kMinRoughness), NoV);
    float3 envBrdf = (f0 * ab.x + saturate(50.0 * f0.y) * ab.y) * multiScatter;
    float coatF = (0.04 + 0.96 * Pow5(1.0 - NoV)) * s.coat;
    float3 c = 0;
    c += ShDiffuse(s.N) * diffuse * ao * (1.0 - coatF) * gFrame.preExposure;
    float3 coatEnv = env;
    if (s.coat > 0.05) coatEnv = planar.rgb * planar.a + (1.0 - planar.a) * (ssr.rgb + (1.0 - ssr.a) * ProbeSpecular(p, R, s.coatRoughness) * specOcc);
    c += env * envBrdf * (1.0 - coatF) + coatEnv * coatF;

    // Orbital searchlight.
    float3 direct = 0;
    float sunNoL = dot(s.N, gFrame.sunDir);
    if (sunNoL > 0.0 && gFrame.sunLux > 0.0) {
        float beam = BeamMask(p);
        if (beam > 0.0) {
            LightSample ls;
            ls.Lspec = gFrame.sunDir;
            ls.noL = sunNoL;
            ls.sinAlpha = 0.006;
            ls.specScale = 1.0;
            ls.radiance = gFrame.sunColor * gFrame.sunLux * beam * SunShadow(p, s.N, viewZ, noise, 8u);
            direct += EvaluateLight(s, V, NoV, multiScatter, ls);
        }
    }
    uint at = ClusterOffset(uv, viewZ);
    for (uint w = 0; w < AE_LIGHT_WORDS; ++w) {
        uint bits = BYTES(gFrame.bufClusters).Load(at + w * 4u);
        while (bits) {
            uint b = firstbitlow(bits);
            bits &= bits - 1u;
            GpuLight l = AE_BUF(bufLights, gFrame.bufLights)[w * 32u + b];
            LightSample ls;
            float3 L;
            float d;
            if (!SampleLight(l, p, s.N, R, ls, L, d)) continue;
            if (l.shadowIndex != AE_INVALID) ls.radiance *= SpotShadow(l.shadowIndex, p, s.N, L, d, noise, 8u);
            if (l.flags & AE_LF_VISIBLE_SOURCE) ls.specScale = 1.0 - covered;
            direct += EvaluateLight(s, V, NoV, multiScatter, ls);
        }
    }
    // Contact-scale occlusion also dims small-scale direct light a little, as inter-reflection is missing.
    c += direct * lerp(1.0, ao, 0.35) * gFrame.preExposure;
    c += TEX2D(pc.emissive).Load(px).rgb;

    if (gFrame.debugView == 1u) c = s.baseColor;
    else if (gFrame.debugView == 2u) c = s.N * 0.5 + 0.5;
    else if (gFrame.debugView == 3u) c = s.roughness;
    else if (gFrame.debugView == 4u) c = float3(planar.a, (1.0 - planar.a) * ssr.a, (1.0 - planar.a) * (1.0 - ssr.a));
    else if (gFrame.debugView == 5u) c = ao;
    else if (gFrame.debugView == 6u) c = env;
    else if (gFrame.debugView == 7u) c = g0.a;
    else c = ApplyFog(c, uv, viewZ, p, float2(noise, noise2));
    RW2D(pc.dst)[id.xy] = float4(min(max(c, 0.0), 64000.0), 0);  // alpha collects TAA reactivity
}
