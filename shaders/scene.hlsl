// All instanced geometry. One vertex shader fetches the visible list, instance, archetype and vertex from
// bindless buffers; the pixel entry points cover depth, G-buffer, the lite forward path used by planar
// and probe views, and holograms.
#include "instance.hlsli"
#include "materials.hlsli"
#include "lighting.hlsli"
#include "fog.hlsli"

struct ScenePush {
    uint view;
    uint flags;       // 1 = apply fog along the reflected leg only (planar), 2 = probe view
    uint indirect;    // unused by graphics, keeps the layout shared
    uint pad;
};
AE_PUSH(ScenePush, pc);

struct VsOut {
    precise float4 pos : SV_Position;
    float4 posAo : TEXCOORD0;    // camera-relative position, baked occlusion
    float3 normal : TEXCOORD1;   // world space
    float4 objU : TEXCOORD2;     // object position in metres, uv.x
    float4 prevV : TEXCOORD3;    // previous clip xyw, uv.y
    nointerpolation uint2 ids : TEXCOORD4;  // instance, packed | part << 27
    nointerpolation float2 lens : TEXCOORD5;  // half size of a lens quad in metres, 0 for ordinary geometry
#ifdef CLIP_PLANE
    float clip : SV_ClipDistance0;
#endif
};

VsOut SceneVS(uint vid : SV_VertexID, AE_VS_INSTANCE) {
    GpuVisible vis = AE_BUF(bufVisible, gFrame.bufVisible)[AE_INSTANCE_INDEX];
    GpuInstance inst = AE_BUF(bufInstances, gFrame.bufInstances)[vis.instance];
    GpuCell cell = AE_BUF(bufCells, gFrame.bufCells)[vis.packed & 0xffffu];
    GpuArchetype a = AE_BUF(bufArchetypes, gFrame.bufArchetypes)[InstArchetype(inst)];
    GpuVertex vtx = AE_BUF(bufVertices, gFrame.bufVertices)[vid];
    ViewConstants v = AE_BUF(bufViews, gFrame.bufViews)[pc.view];
    Xform x = InstanceTransform(inst, cell);

    const uint flags = inst.state >> 24;
    const uint part = (vtx.positionZPart >> 16) & 15u, limb = (vtx.positionZPart >> 20) & 15u;
    float3 q = float3(UnpackSnorm2(vtx.positionXY), UnpackSnorm2(vtx.positionZPart).x);
    float3 local = a.boundsCenter + a.boundsHalf * q;
    float3 n = OctDecode(UnpackSnorm2(vtx.normal));
    float3 now = local, before = local;
    const bool isLens = limb == AE_LIMB_LENS;
    if (flags & AE_INST_CROWD) {
        const bool walking = (flags & AE_INST_TRAFFIC) != 0;
        now = CrowdPose(local, isLens ? 0u : limb, InstPhase(inst), walking, gFrame.time);
        before = CrowdPose(local, isLens ? 0u : limb, InstPhase(inst), walking, gFrame.prevTime);
    }
    float3 scale = x.scale;
    float3 posRel, prevRel, normal;
    float3 object = local * scale;
    float2 lens = 0;
    if (isLens) {
        float3 centre = x.pos + RotateQ(x.rot, now * scale), was = x.prevPos + RotateQ(x.rot, before * scale);
        Lens q = LensCorner(v, x, centre, float3(f16tof32(vtx.uv), f16tof32(vtx.uv >> 16), f16tof32(vtx.normal)) * scale, vtx.normal >> 16);
        posRel = q.pos;
        prevRel = posRel + (was - centre);
        normal = normalize(v.eye - centre);
        object = float3(q.offset, 0);
        lens = q.size;
    } else if (a.flags & AE_ARCH_TUBE) {
        // The cross-section turns its first corner (local -Y) towards the eye and is stretched sideways, so that
        // even the three-sided LOD has exactly the silhouette TubeProfile() expects.
        float3 axis = RotateQ(x.rot, float3(0, 0, 1)), toEye = v.eye - x.pos;
        float3 front = toEye - axis * dot(toEye, axis);
        front = dot(front, front) > 1e-8 ? normalize(front) : RotateQ(x.rot, float3(1, 0, 0));
        float3 side = cross(axis, front), onAxis = x.pos + axis * (local.z * scale.z);
        float ppm = v.lodFactor / max(mul(v.viewProj, float4(onAxis, 1)).w, 0.01);
        const uint lod = (vis.packed >> 25) & 3u;
        TubePixels t = TubeWidth(scale.x, ppm, gFrame.neonMinPixels, (a.category & AE_CAT_EMISSIVE) != 0);
        scale.xy = 0.5 * (t.width + t.skirt) / ppm;
        scale.x *= lod == 0 ? 1.0 : (lod == 1 ? 1.0514622 : 1.1547005);  // 1 / largest sine of 8, 5 and 3 corners
        posRel = onAxis - front * (local.y * scale.y) + side * (local.x * scale.x);
        prevRel = posRel + (x.prevPos - x.pos);
        object = local * scale;
        normal = normalize(side * n.x - front * n.y + axis * n.z);
    } else {
        posRel = x.pos + RotateQ(x.rot, now * scale);
        prevRel = x.prevPos + RotateQ(x.rot, before * scale);
        normal = RotateQ(x.rot, normalize(n / max(scale, 1e-4)));
    }

    VsOut o;
    o.pos = mul(v.viewProj, float4(posRel, 1));
    o.posAo = float4(posRel, float(vtx.positionZPart >> 24) / 255.0);
    o.normal = normal;
    o.objU = float4(object, f16tof32(vtx.uv));
    o.prevV = float4(mul(gFrame.prevViewProj, float4(prevRel, 1)).xyw, f16tof32(vtx.uv >> 16));
    o.ids = uint2(vis.instance, (vis.packed & 0x07ffffffu) | (part << 27));
    o.lens = lens;
#ifdef CLIP_PLANE
    o.clip = dot(v.clipPlane, float4(posRel, 1));
#endif
    return o;
}

// Position-only variant for the depth prepass and shadow maps. Must produce bit-identical positions to
// SceneVS, which is why both share the code and the output is `precise`.
struct DepthOut {
    precise float4 pos : SV_Position;
    nointerpolation uint packed : TEXCOORD0;
};
DepthOut DepthVS(uint vid : SV_VertexID, AE_VS_INSTANCE) {
#ifdef __spirv__
    VsOut s = SceneVS(vid, aeInstance);
#else
    VsOut s = SceneVS(vid, aeInstance, aeStart);
#endif
    DepthOut o;
    o.pos = s.pos;
    o.packed = s.ids.y;
    return o;
}

// Dithered LOD crossfade. The outgoing and incoming LOD use complementary patterns, so together they cover
// every pixel exactly once and neither needs blending.
void FadeClip(uint packed, float2 pixel) {
    float fade = float((packed >> 16) & 255u) / 255.0;
    const bool invert = ((packed >> 24) & 1u) != 0;
    if (fade >= 1.0 && !invert) return;
    float d = InterleavedGradientNoise(floor(pixel), gFrame.frameIndex) * 0.998 + 0.001;
    if (invert ? d < fade : d >= fade) discard;
}

void DepthFadePS(DepthOut i) { FadeClip(i.packed, i.pos.xy); }

MaterialInput BuildInput(VsOut i, bool front, float3 eye, bool lite, out GpuInstance inst) {
    inst = AE_BUF(bufInstances, gFrame.bufInstances)[i.ids.x];
    GpuArchetype a = AE_BUF(bufArchetypes, gFrame.bufArchetypes)[InstArchetype(inst)];
    MaterialInput m;
    m.m = AE_BUF(bufMaterials, gFrame.bufMaterials)[a.materialBase + (i.ids.y >> 27)];
    m.posRel = i.posAo.xyz;
    m.eye = eye;
    m.N = normalize(i.normal);
    m.objPos = i.objU.xyz;
    m.scale = float3(f16tof32(inst.scaleXY), f16tof32(inst.scaleXY >> 16), f16tof32(inst.scaleZArch));
    m.rot = UnpackQuat(inst.rotation);
    m.uv = float2(i.objU.w, i.prevV.w);
    m.tint = InstTint(inst);
    m.phase = InstPhase(inst);
    m.emissiveScale = InstEmissive(inst) * aeFlicker((inst.state >> 24) & AE_INST_FLICKER_MASK, m.phase, gFrame.time);
    m.thin = 0.0;
    if (i.lens.y > 0.0) {
        float ppm = AE_BUF(bufViews, gFrame.bufViews)[pc.view].lodFactor / i.pos.w;
        m.emissiveScale *= TubeProfile(TubeWidth(i.lens.x, ppm, gFrame.neonMinPixels, true), i.objU.x * ppm) *
                           TubeProfile(TubeWidth(i.lens.y, ppm, gFrame.neonMinPixels, true), i.objU.y * ppm);
    } else if (a.flags & AE_ARCH_TUBE) {
        float ppm = AE_BUF(bufViews, gFrame.bufViews)[pc.view].lodFactor / i.pos.w;
        TubePixels t = TubeWidth(m.scale.x, ppm, gFrame.neonMinPixels, (a.category & AE_CAT_EMISSIVE) != 0);
        m.emissiveScale *= TubeProfile(t, i.objU.x * ppm);
        m.thin = t.skirt;
    }
    m.wetMask = InstWetness(inst);
    m.ao = i.posAo.w;
    m.noise = BlueNoise(uint2(i.pos.xy), gFrame.frameIndex);
    m.lite = lite;
    m.ddxPos = ddx(i.posAo.xyz);
    m.ddyPos = ddy(i.posAo.xyz);
    m.ddxUv = ddx(m.uv);
    m.ddyUv = ddy(m.uv);
    return m;
}

struct GBuffer {
    float4 base : SV_Target0;      // base colour (sRGB view), puddle coverage
    float4 normal : SV_Target1;    // octahedral normal, roughness
    float4 material : SV_Target2;  // metallic, F0 / 0.16 (sqrt), occlusion, clear coat
    float3 emissive : SV_Target3;  // pre-exposed
    float2 motion : SV_Target4;    // current uv - previous uv, unjittered
};

GBuffer ShadeGBuffer(VsOut i, bool front) {
    GpuInstance inst;
    MaterialInput m = BuildInput(i, front, 0.0, false, inst);
    float puddle;
    Surface s = EvaluateMaterial(m, puddle);
    GBuffer g;
    g.base = float4(saturate(s.baseColor), puddle);
    g.normal = float4(EncodeNormal10(s.N), saturate(s.roughness), 0);
    g.material = float4(saturate(s.metallic), sqrt(saturate(s.f0 / 0.16)), saturate(s.ao), saturate(s.coat));
    g.emissive = min(s.emissive * gFrame.preExposure, 64000.0);
    float2 nowNdc = i.pos.xy * gFrame.invRenderSize * 2.0 - 1.0 - gFrame.jitter;
    g.motion = (nowNdc - i.prevV.xy / i.prevV.z) * 0.5;
    return g;
}

[earlydepthstencil]
GBuffer GBufferPS(VsOut i, bool front : SV_IsFrontFace) { return ShadeGBuffer(i, front); }

// Without the depth prepass the fade test has to run here, which disables early depth writes.
GBuffer GBufferFadePS(VsOut i, bool front : SV_IsFrontFace) {
    FadeClip(i.ids.y, i.pos.xy);
    return ShadeGBuffer(i, front);
}

// --- Lite forward shading: planar reflections and the probe cube -----------------------------------
float4 LitePS(VsOut i, bool front : SV_IsFrontFace) : SV_Target0 {
    ViewConstants v = AE_BUF(bufViews, gFrame.bufViews)[pc.view];
    GpuInstance inst;
    MaterialInput m = BuildInput(i, front, v.eye, true, inst);
    float puddle;
    Surface s = EvaluateMaterial(m, puddle);
    float3 p = m.posRel, V = normalize(v.eye - p), R = reflect(-V, s.N);
    float NoV = max(dot(s.N, V), 1e-3);
    float3 c = s.emissive;
    // Diffuse-only sky and bounce, one-tap sun, and the frame's most important lights.
    c += ShDiffuse(s.N) * DiffuseColor(s) * s.ao;
    float2 ab = EnvBrdf(s.roughness, NoV);
    c += ShDiffuse(R) * (SpecularColor(s) * ab.x + ab.y) * s.ao;
    float noL = dot(s.N, gFrame.sunDir);
    if (noL > 0.0) {
        float beam = BeamMask(p);
        float viewZ = dot(p, gFrame.cameraFwd);
        c += DiffuseColor(s) / PI * noL * gFrame.sunColor * gFrame.sunLux * beam * (viewZ > 0.0 ? SunShadow(p, s.N, viewZ, 0.5, 1u) : 1.0);
    }
    float3 multiScatter = MultiScatter(SpecularColor(s), max(s.roughness, kMinRoughness), NoV);
    uint count = BYTES(gFrame.bufLiteLights).Load(0);
    for (uint k = 0; k < count; ++k) {
        GpuLight l = AE_BUF(bufLights, gFrame.bufLights)[BYTES(gFrame.bufLiteLights).Load(4u + k * 4u)];
        LightSample ls;
        float3 L;
        float d;
        if (!SampleLight(l, p, s.N, R, ls, L, d)) continue;
        if (l.shadowIndex != AE_INVALID) ls.radiance *= SpotShadow(l.shadowIndex, p, s.N, L, d, 0.5, 1u);
        c += EvaluateLight(s, V, NoV, multiScatter, ls);
    }
    float hit = length(p - v.eye);
    if (pc.flags & 1u) {
        // Only the leg from the mirror to the object: the camera-to-mirror leg is fogged with the main image.
        float de = dot(v.clipPlane, float4(v.eye, 1)), dp = dot(v.clipPlane, float4(p, 1));
        float t = saturate(de / (de - dp));
        float3 cross_ = lerp(v.eye, p, t);
        c = AnalyticFog(c, cross_, p);
        hit = length(p - cross_);
    } else if (pc.flags & 2u) {
        c = AnalyticFog(c, v.eye, p);
    }
    return float4(min(c * gFrame.preExposure, 64000.0), hit);
}

// --- Holograms -------------------------------------------------------------------------------------
float4 ShadeHolo(VsOut i, bool front) {
    FadeClip(i.ids.y, i.pos.xy);
    ViewConstants v = AE_BUF(bufViews, gFrame.bufViews)[pc.view];
    GpuInstance inst;
    MaterialInput m = BuildInput(i, front, v.eye, true, inst);
    float2 size = max(m.scale.xz, 0.2);
    float2 fw = abs(m.ddxUv) + abs(m.ddyUv);
    // Unstable projection: slow vertical roll, occasional horizontal tear.
    float tear = step(0.985, Hash21(float2(floor(m.uv.y * 24.0), floor(gFrame.time * 9.0) + m.phase * 77.0))) * 0.03;
    float2 uv = float2(m.uv.x + tear, m.uv.y);
    float3 art = SignArt(uv, size, fw, m.phase, m.tint, gFrame.time);
    float rows = size.y * 9.0;  // one scan line every 11 cm, filtered away before it can alias
    float scan = lerp(0.62 + 0.76 * FilteredPulse(uv.y * rows - gFrame.time * 1.3, 0.0, 0.5, fw.y * rows), 1.0, saturate(fw.y * rows * 1.2 - 0.3));
    float2 e = min(m.uv, 1.0 - m.uv) * size;
    float soft = saturate(min(e.x, e.y) / 0.5);
    float NoV = abs(dot(m.N, normalize(v.eye - m.posRel)));
    float facing = smoothstep(0.02, 0.35, NoV);
    float3 c = art * scan * soft * facing * m.m.emissiveNits * m.emissiveScale;
    float a = 0.10 * soft * facing;
    float2 screenUv = i.pos.xy * gFrame.invRenderSize;
    float viewZ = i.pos.w;
    c *= gFrame.preExposure;
    if (pc.flags == 0u) {
        float4 f = SampleFog(screenUv, min(viewZ, gFrame.fogFar), m.noise);
        c *= f.a;
        a *= f.a;
    }
    return float4(c, a);
}
float4 HoloPS(VsOut i, bool front : SV_IsFrontFace) : SV_Target0 { return ShadeHolo(i, front); }

struct HoloMain { float4 color : SV_Target0; float2 motion : SV_Target1; };
HoloMain HoloMainPS(VsOut i, bool front : SV_IsFrontFace) {
    HoloMain o;
    o.color = ShadeHolo(i, front);
    o.motion = (i.pos.xy * gFrame.invRenderSize * 2.0 - 1.0 - gFrame.jitter - i.prevV.xy / i.prevV.z) * 0.5;
    return o;
}
