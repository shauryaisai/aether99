// Deterministic world generation. A cell is a pure function of (seed, x, y, kind): no global state, no
// dependence on load order, so any worker thread can produce any cell and unloaded cells can always be
// rebuilt bit-for-bit. Runtime changes live in the DamageJournal, not in the generator.
#pragma once
#include <cstdint>
#include <vector>

#include "core/math.h"
#include "shared/gpu_types.h"
#include "world/archetypes.h"

namespace aether {

constexpr float kCellSize = 64.0f;
constexpr int kLaneRunCells = 4;  // traffic lanes wrap every 256 m

// Streaming layers. Each has its own ring radius and vertical band.
enum class CellKind : uint8_t { Shell, Structure, PropsTrench, PropsStreet, PropsMid, PropsAerial, Traffic, Count };
const char* cellKindName(CellKind k);

struct CellKey {
    int32_t x = 0, y = 0;
    CellKind kind = CellKind::Shell;
    bool operator==(const CellKey& o) const { return x == o.x && y == o.y && kind == o.kind; }
};
struct CellKeyHash {
    size_t operator()(const CellKey& k) const;
};

struct LightDef {
    Vec3 position;      // relative to the cell origin
    float range = 20;
    Vec3 color;         // cd for point/spot, cd/m^2 for rect
    uint32_t type = AE_LIGHT_POINT;
    Vec3 dir{0, 0, -1};
    Vec3 axisU, axisV;  // rect half extents
    float cosInner = 0.9f, cosOuter = 0.5f;
    float sourceRadius = 0.05f;
    uint32_t flickerClass = AE_FLICKER_STEADY;
    float phase = 0;
    uint32_t flags = 0;
    float fogScale = 1;
};

enum PlaneKind : uint32_t { PlaneBoulevard, PlanePlaza, PlaneLobby, PlaneDock };

struct PlaneDef {
    Vec3 center;  // relative to the cell origin
    Vec3 axisU{1, 0, 0}, axisV{0, 1, 0};
    float halfU = 1, halfV = 1;
    PlaneKind kind = PlaneBoulevard;
};

// Steam vents and other local density sources for the froxel volume.
struct FogVolumeDef {
    Vec3 position;
    float radius = 2, height = 6, density = 0.1f;
};

// A run of instances sharing one GpuCell: the static group, or one traffic / pedestrian lane.
struct InstanceGroup {
    uint32_t first = 0, count = 0;
    Vec3 animDir{0, 1, 0};
    float speed = 0, length = 0, axisLo = 0;
    AABB bounds;
};

struct CellPayload {
    CellKey key;
    std::vector<gpu::GpuInstance> instances;
    std::vector<InstanceGroup> groups;
    std::vector<LightDef> lights;
    std::vector<PlaneDef> planes;
    std::vector<FogVolumeDef> fogVolumes;
    uint64_t contentHash = 0;
    size_t gpuBytes() const { return instances.size() * sizeof(gpu::GpuInstance); }
};

struct WorldDesc {
    uint64_t seed = 0x2099AE7Eull;
    float density = 1.0f;  // prop density multiplier for stress tests
};

Vec3 cellOrigin(CellKey key);
CellPayload generateCell(const WorldDesc& world, CellKey key);

// Fields of the packed instance, for CPU-side users (lights attached to vehicles, damage).
inline int instanceArch(const gpu::GpuInstance& i) { return static_cast<int>(i.scaleZArch >> 16); }
inline uint32_t instanceFlags(const gpu::GpuInstance& i) { return i.state >> 24; }

// Position of a lane instance along its wrap length. Same arithmetic as instance.hlsli.
inline float laneWrap(float along, float axisLo, float length, float offset) {
    float u = along - axisLo + offset;
    return axisLo + (u - std::floor(u / length) * length);
}

}  // namespace aether
