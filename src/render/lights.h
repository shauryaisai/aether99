// Collects what the frame needs from resident cells and the simulation: the 256 most useful lights, shadow
// casters, steam volumes, mirror rectangles and spark emitters.
#pragma once
#include <vector>

#include "core/cvars.h"
#include "render/gpu_scene.h"
#include "render/planar_select.h"

namespace aether {

// A light the simulation places directly, in world space (patrol searchlights, the player's headlights).
struct DynamicLight {
    DVec3 position;
    LightDef def;          // def.position is ignored
    bool castShadow = false;
    float priority = 1;    // multiplies the importance score
};

struct GatherInput {
    DVec3 camera;
    Vec3 forward;
    Vec4 frustum[6];
    double time = 0;
    const std::vector<DynamicLight>* dynamics = nullptr;
};
struct SpotShadowView { uint32_t light; Mat4 viewProj; float tanHalf; Vec3 position, dir; float range; };

struct GatheredLights {
    std::vector<gpu::GpuLight> lights;
    std::vector<uint32_t> lite;              // indices for planar and probe views
    std::vector<SpotShadowView> shadows;
    std::vector<gpu::GpuFogVolume> fog;
    std::vector<PlaneRect> planes;
    std::vector<Vec4> sparks;                // xyz camera relative, w seed
    uint32_t candidates = 0, dropped = 0;
};

void gatherLights(const GpuScene& scene, const GatherInput& in, const CVars& cv, GatheredLights& out);

}  // namespace aether
