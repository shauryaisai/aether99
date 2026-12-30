#include "render/lights.h"

#include <algorithm>
#include <cmath>

#include "shared/flicker.h"

namespace aether {

namespace {

struct Candidate {
    gpu::GpuLight light;
    float score;
    bool shadow;
};

gpu::GpuLight toGpu(const LightDef& d, Vec3 posRel, float time) {
    gpu::GpuLight l{};
    l.position = posRel;
    l.range = d.range;
    l.color = d.color * gpu::aeFlicker(d.flickerClass, d.phase, time);
    l.type = d.type;
    l.dir = d.dir;
    l.cosOuter = d.cosOuter;
    l.axisU = d.axisU;
    l.cosInner = d.cosInner;
    l.axisV = d.axisV;
    l.sourceRadius = d.sourceRadius;
    l.shadowIndex = 0xffffffffu;
    l.flags = d.flags;
    l.fogScale = d.fogScale;
    return l;
}

float luminousIntensity(const gpu::GpuLight& l) {
    float c = 0.2126f * l.color.x + 0.7152f * l.color.y + 0.0722f * l.color.z;
    return l.type == AE_LIGHT_RECT ? c * 4.0f * length(l.axisU) * length(l.axisV) : c;
}

bool sphereInFrustum(const Vec4 f[6], Vec3 c, float r) {
    for (int i = 0; i < 6; ++i)
        if (f[i].x * c.x + f[i].y * c.y + f[i].z * c.z + f[i].w < -r) return false;
    return true;
}

}  // namespace

void gatherLights(const GpuScene& scene, const GatherInput& in, const CVars& cv, GatheredLights& out) {
    out = {};
    const float time = static_cast<float>(in.time);
    std::vector<Candidate> cand;
    auto consider = [&](const LightDef& d, Vec3 p, float priority, bool shadow) {
        const float dist = length(p);
        if (dist > 420.0f + d.range) return;
        const bool seen = sphereInFrustum(in.frustum, p, d.range);
        if (!seen && dist > 70.0f) return;  // near lights still matter for reflections and fog behind the camera
        gpu::GpuLight l = toGpu(d, p, time);
        const float nominal = luminousIntensity(toGpu(d, p, 0));
        // On-screen footprint of the lit area times its brightness. Uses the unflickered value so a buzzing
        // sign does not drop out of the list.
        const float cover = d.range / std::max(dist, 0.35f * d.range);
        cand.push_back({l, std::sqrt(nominal) * cover * cover * (seen ? 1.0f : 0.12f) * priority, shadow});
    };

    // Traffic: nearest vehicles contribute headlights and tail bars.
    struct Vehicle { Vec3 p, dir; int arch; float dist; };
    std::vector<Vehicle> vehicles;

    for (const auto& [key, c] : scene.cells()) {
        const Vec3 origin{static_cast<float>(static_cast<double>(key.x) * kCellSize - in.camera.x), static_cast<float>(static_cast<double>(key.y) * kCellSize - in.camera.y), static_cast<float>(-in.camera.z)};
        const CellPayload& p = *c.payload;
        for (const LightDef& d : p.lights) {
            const Vec3 at = d.position + origin;
            consider(d, at, 1.0f, false);
            if (d.flickerClass == AE_FLICKER_BROKEN && length(at) < 70.0f && out.sparks.size() < 8) out.sparks.push_back({at.x, at.y, at.z, d.phase + 0.013f * static_cast<float>(out.sparks.size())});
        }
        for (const FogVolumeDef& v : p.fogVolumes) {
            const Vec3 at = v.position + origin;
            if (length(at) < 130.0f && sphereInFrustum(in.frustum, at + Vec3{0, 0, v.height * 0.5f}, v.height)) {
                gpu::GpuFogVolume g{};
                g.position = at; g.radius = v.radius; g.height = v.height; g.density = v.density;
                out.fog.push_back(g);
            }
        }
        for (const PlaneDef& d : p.planes) {
            PlaneRect r;
            r.center = d.center + origin;
            r.axisU = d.axisU; r.axisV = d.axisV; r.halfU = d.halfU; r.halfV = d.halfV;
            r.kind = d.kind;
            const Vec3 world = d.center + cellOrigin(key);
            r.worldD = dot(cross(d.axisU, d.axisV), world);
            out.planes.push_back(r);
        }
        if (key.kind != CellKind::Traffic) continue;
        for (const InstanceGroup& g : p.groups) {
            const float offset = static_cast<float>(std::fmod(static_cast<double>(g.speed) * in.time, static_cast<double>(std::max(g.length, 1.0f))));
            for (uint32_t i = 0; i < g.count; ++i) {
                const gpu::GpuInstance& inst = p.instances[g.first + i];
                const int a = instanceArch(inst);
                if (a != ArchCarGround && a != ArchCarHover && a != ArchTruckHover) continue;
                const float along = dot(inst.position, g.animDir);
                const Vec3 at = inst.position + g.animDir * (laneWrap(along, g.axisLo, g.length, offset) - along) + origin;
                const float dist = length(at);
                if (dist < 170.0f && sphereInFrustum(in.frustum, at, 40.0f)) vehicles.push_back({at, g.animDir, a, dist});
            }
        }
    }
    std::sort(vehicles.begin(), vehicles.end(), [](const Vehicle& a, const Vehicle& b) { return a.dist < b.dist; });
    for (size_t i = 0; i < vehicles.size() && i < 26; ++i) {
        const Vehicle& v = vehicles[i];
        const ArchInfo& info = archInfo(v.arch);
        if (i < 14) {
            LightDef h;
            h.type = AE_LIGHT_SPOT;
            h.dir = normalize(v.dir + Vec3{0, 0, v.arch == ArchCarGround ? -0.055f : -0.16f});
            h.color = Vec3{0.92f, 0.96f, 1.0f} * 7500.0f;
            h.cosInner = 0.985f;
            h.cosOuter = 0.86f;
            h.range = 46;
            h.sourceRadius = 0.12f;
            h.flags = AE_LF_VISIBLE_SOURCE | AE_LF_FOG;
            h.fogScale = 0.8f;
            consider(h, v.p + v.dir * (info.half.y + 0.15f) + Vec3{0, 0, info.center.z - 0.12f}, 1.0f, v.arch == ArchCarGround);
        }
        LightDef t;  // wide spot facing backwards, so a car never lights its own bodywork
        t.type = AE_LIGHT_SPOT;
        t.dir = normalize(Vec3{0, 0, -0.25f} - v.dir);
        t.cosInner = 0.75f;
        t.cosOuter = 0.05f;
        t.color = Vec3{1.0f, 0.045f, 0.03f} * 130.0f;
        t.range = 9;
        t.sourceRadius = 0.3f;
        t.flags = AE_LF_VISIBLE_SOURCE | AE_LF_FOG;
        consider(t, v.p - v.dir * (info.half.y + 0.12f) + Vec3{0, 0, info.center.z}, 0.8f, false);
    }
    if (in.dynamics)
        for (const DynamicLight& d : *in.dynamics)
            consider(d.def, {static_cast<float>(d.position.x - in.camera.x), static_cast<float>(d.position.y - in.camera.y), static_cast<float>(d.position.z - in.camera.z)}, d.priority, d.castShadow);

    out.candidates = static_cast<uint32_t>(cand.size());
    // Ties broken by position, so the order never depends on hash-map iteration.
    auto better = [](const Candidate& a, const Candidate& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.light.position.x != b.light.position.x) return a.light.position.x < b.light.position.x;
        if (a.light.position.y != b.light.position.y) return a.light.position.y < b.light.position.y;
        return a.light.position.z < b.light.position.z;
    };
    std::sort(cand.begin(), cand.end(), better);
    if (cand.size() > AE_MAX_LIGHTS) {
        // Fade the tail of the list towards the cut, so a light entering or leaving never pops.
        const float cut = cand[AE_MAX_LIGHTS].score;
        out.dropped = static_cast<uint32_t>(cand.size()) - AE_MAX_LIGHTS;
        cand.resize(AE_MAX_LIGHTS);
        for (Candidate& c : cand) c.light.color = c.light.color * saturate((c.score / std::max(cut, 1e-6f) - 1.0f) * 6.0f);
    }
    for (const Candidate& c : cand) out.lights.push_back(c.light);
    for (uint32_t i = 0; i < out.lights.size() && out.lite.size() < AE_LITE_LIGHTS; ++i) out.lite.push_back(i);

    // Shadow maps go to requested casters first, then to the best remaining spot lights near the camera.
    std::vector<uint32_t> order;
    for (int pass = 0; pass < 2; ++pass)
        for (uint32_t i = 0; i < cand.size(); ++i)
            if (cand[i].light.type == AE_LIGHT_SPOT && cand[i].shadow == (pass == 0) && length(cand[i].light.position) < (pass ? 45.0f : 160.0f)) order.push_back(i);
    const size_t want = static_cast<size_t>(std::clamp(cv.shadowSpots, 0.0f, static_cast<float>(AE_MAX_SPOT_SHADOWS)));
    for (size_t k = 0; k < order.size() && k < want; ++k) {
        gpu::GpuLight& l = out.lights[order[k]];
        l.shadowIndex = static_cast<uint32_t>(k);
        SpotShadowView s;
        s.light = order[k];
        s.position = l.position;
        s.dir = l.dir;
        s.range = l.range;
        s.tanHalf = std::min(std::sqrt(std::max(1.0f - l.cosOuter * l.cosOuter, 0.0f)) / std::max(l.cosOuter, 0.1f) * 1.04f, 4.0f);
        const Vec3 up = std::fabs(l.dir.z) > 0.95f ? Vec3{0, 1, 0} : Vec3{0, 0, 1};
        s.viewProj = perspectiveReverseZ(s.tanHalf, s.tanHalf, 0.12f) * viewRotation(l.dir, up) * translation(-l.position);
        out.shadows.push_back(s);
    }
    std::sort(out.fog.begin(), out.fog.end(), [](const gpu::GpuFogVolume& a, const gpu::GpuFogVolume& b) { return dot(a.position, a.position) < dot(b.position, b.position); });
    if (out.fog.size() > 24) out.fog.resize(24);
}

}  // namespace aether
