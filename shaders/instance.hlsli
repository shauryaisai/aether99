// Instance decoding and stateless animation. Culling, every vertex shader and the CPU (laneWrap in world.h)
// evaluate the same functions, so an animated instance is always culled where it is drawn.
#ifndef AETHER_INSTANCE_HLSLI
#define AETHER_INSTANCE_HLSLI
#include "common.hlsli"

struct Xform {
    float3 pos;       // camera relative
    float3 prevPos;   // same instance one frame earlier, still relative to the CURRENT camera
    float4 rot;
    float3 scale;
};

uint InstArchetype(GpuInstance i) {
    uint a = i.scaleZArch >> 16;
    // Destructible cover: the damage byte selects the archetype variant (thresholds match world/damage.h).
    if (AE_BUF(bufArchetypes, gFrame.bufArchetypes)[a].flags & AE_ARCH_DAMAGE) {
        uint d = (i.state >> 8) & 255u;
        a += d >= 200u ? 2u : (d >= 85u ? 1u : 0u);
    }
    return a;
}
float InstPhase(GpuInstance i) { return float((i.state >> 16) & 255u) / 255.0; }
float InstWetness(GpuInstance i) { return float(i.state & 255u) / 255.0; }
float3 InstTint(GpuInstance i) { float3 t = float3(i.tintEmissive & 255u, (i.tintEmissive >> 8) & 255u, (i.tintEmissive >> 16) & 255u) / 255.0; return t * t; }
float InstEmissive(GpuInstance i) { uint c = i.tintEmissive >> 24; return c == 0 ? 0.0 : exp2((float(c) - 128.0) / 16.0); }

Xform InstanceTransform(GpuInstance i, GpuCell c) {
    Xform x;
    const uint flags = i.state >> 24;
    float3 p = i.position, q = p;
    if ((flags & AE_INST_TRAFFIC) && c.animLength > 0.0) {
        float along = dot(p, c.animDir);
        float u = along - c.animAxisLo + c.animOffset;
        float wrapped = c.animAxisLo + u - floor(u / c.animLength) * c.animLength;
        p += c.animDir * (wrapped - along);
        q = p - c.animDir * (c.animOffset - c.animPrevOffset);
    }
    if (flags & AE_INST_BOB) {
        float ph = InstPhase(i) * 6.2831853;
        p.z += 0.16 * sin(gFrame.time * 0.9 + ph);
        q.z += 0.16 * sin(gFrame.prevTime * 0.9 + ph);
    }
    x.pos = p + c.originRel;
    x.prevPos = q + c.originRel;
    x.rot = UnpackQuat(i.rotation);
    x.scale = float3(f16tof32(i.scaleXY), f16tof32(i.scaleXY >> 16), f16tof32(i.scaleZArch));
    return x;
}

// Walk cycle: limbs 1/2 swing from the hip, 3/4 from the shoulder.
float3 CrowdPose(float3 p, uint limb, float phase, bool walking, float time) {
    if (limb == 0) return p + float3(0, 0, walking ? 0.018 * abs(sin(time * 5.6 + phase * 6.2831853)) : 0.0);
    float pivot = limb <= 2 ? 0.88 : 1.40;
    float side = (limb == 1 || limb == 4) ? 1.0 : -1.0;
    float amp = walking ? (limb <= 2 ? 0.42 : 0.30) : 0.03;
    float a = side * amp * sin(time * (walking ? 5.6 : 0.8) + phase * 6.2831853);
    float s, c;
    sincos(a, s, c);
    float y = p.y, z = p.z - pivot;
    return float3(p.x, y * c - z * s, y * s + z * c + pivot);
}
// --- Thin tubes -------------------------------------------------------------------------------------
// Phone-wire anti-aliasing (Persson 2012) with an analytic profile. A tube is never thinner than
// r.Neon.MinPixelWidth, and its radiance is scaled so it emits the same flux. Widening alone is not enough: the
// tube still covers one or two pixel columns depending on where it falls, and its flux jumps with that. So the
// pixel shader weights it with a trapezoid, the tube convolved with a box one pixel wide. On any pixel grid those
// samples add up to the tube width exactly, whatever the sub-pixel position.
struct TubePixels {
    float width;  // px, after widening
    float flux;   // radiance scale: true width / widened width
    float skirt;  // px, width of the ramp; 0 for wide tubes, where ordinary edge anti-aliasing is enough
};
TubePixels TubeWidth(float radius, float pixelsPerMetre, float minPixels, bool emissive) {
    TubePixels t;
    float truth = max(2.0 * radius * pixelsPerMetre, 1e-6);
    t.width = max(truth, minPixels);
    t.flux = truth / t.width;
    t.skirt = emissive && minPixels > 0.0 ? 1.0 - smoothstep(4.0, 8.0, t.width) : 0.0;
    return t;
}
// Radiance scale at a distance from the axis, both in pixels.
float TubeProfile(TubePixels t, float d) { return t.flux * (t.skirt > 0.0 ? saturate((0.5 * (t.width + t.skirt) - abs(d)) / t.skirt) : 1.0); }

// --- Small lights -----------------------------------------------------------------------------------
// A tail light 150 m away is a tenth of a pixel high at 1440p. Point sampling hits it in some frames and misses it
// in others, and TAA then rejects the rare hits as noise: the light vanishes, or flashes. So every emissive box has
// a stand-in quad with the tube profile in both directions. It carries the flux of the box, faces the eye, and
// collapses to a point once the box is thick enough to be sampled properly.
struct Lens {
    float3 pos;
    float2 offset;  // metres from the centre line, along and across
    float2 size;    // projected half length and half width in metres; 0 when collapsed
};
Lens LensCorner(ViewConstants v, Xform x, float3 centre, float3 h, uint corner) {
    Lens o;
    o.pos = centre;
    o.offset = o.size = 0;
    if (v.flags & AE_VF_ORTHO) return o;
    const float3 ax[3] = {RotateQ(x.rot, float3(1, 0, 0)), RotateQ(x.rot, float3(0, 1, 0)), RotateQ(x.rot, float3(0, 0, 1))};
    float3 dir = normalize(v.eye - centre), c = float3(dot(ax[0], dir), dot(ax[1], dir), dot(ax[2], dir));
    float3 len = h * sqrt(saturate(1.0 - c * c));
    const uint k = len.x >= len.y ? (len.x >= len.z ? 0u : 2u) : (len.y >= len.z ? 1u : 2u);  // longest side as seen
    float3 up = normalize(cross(dir, ax[k])), along = cross(up, dir);
    float2 size = float2(len[k], dot(h, abs(float3(dot(ax[0], up), dot(ax[1], up), dot(ax[2], up)))));

    // The ends of a long strip sit at different depths, so each end is sized on its own; the far one decides.
    const float2 side = float2(corner == 1u || corner == 2u ? 1.0 : -1.0, corner >= 2u ? 1.0 : -1.0);
    float3 end = centre + ax[k] * (h[k] * side.x);
    float w = mul(v.viewProj, float4(end, 1)).w, other = mul(v.viewProj, float4(2.0 * centre - end, 1)).w;
    if (TubeWidth(size.y, v.lodFactor / max(max(w, other), 0.01), gFrame.neonMinPixels, true).skirt <= 0.0) return o;
    float ppm = v.lodFactor / max(w, 0.01);
    TubePixels l = TubeWidth(size.x, ppm, gFrame.neonMinPixels, true), t = TubeWidth(size.y, ppm, gFrame.neonMinPixels, true);
    float2 outer = 0.5 * float2(l.width + l.skirt, t.width + t.skirt) / ppm;
    float3 p = end + along * (side.x * (outer.x - size.x)) + up * (side.y * outer.y);
    // Slide along the view ray until the quad clears its own box and, widened, the hull it sits on: same place on
    // screen, a little nearer.
    float3 across = h * abs(c);
    across[k] = 0.0;
    float lift = min((dot(across, 1.0) + 0.01 + 2.4 / ppm) / length(v.eye - end), 0.5);
    o.pos = p + (v.eye - p) * lift;
    o.offset = side * outer * (1.0 - lift);
    o.size = size * (1.0 - lift);
    return o;
}

#endif
