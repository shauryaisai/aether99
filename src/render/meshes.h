// Procedural geometry for every archetype. Stands in for authored assets; the vertex layout, LOD chain and
// part ids are the real contract an importer has to meet.
#pragma once
#include <cstdint>
#include <vector>

#include "core/math.h"
#include "shared/gpu_types.h"
#include "world/archetypes.h"

namespace aether {

struct RawVertex {
    Vec3 p, n;
    Vec2 uv;
    uint8_t part = 0, limb = 0;
    float ao = 1;
};
struct RawMesh {
    std::vector<RawVertex> v;
    std::vector<uint32_t> i;  // counter-clockwise seen from outside
    size_t triangles() const { return i.size() / 3; }
};

int meshLodCount(int arch);
// Every box of a part named in `emissiveParts` also gets a lens quad, which keeps small lights from flickering once
// they are thinner than a few pixels.
RawMesh buildMesh(int arch, int lod, uint32_t emissiveParts = 0);
gpu::GpuVertex packVertex(const RawVertex& v, const ArchInfo& bounds);

}  // namespace aether
