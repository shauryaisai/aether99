// Material library. One table for every surface in the slice, authored against measured reference values;
// docs/03 is generated from it.
#pragma once
#include <string>
#include <vector>

#include "shared/gpu_types.h"
#include "world/archetypes.h"

namespace aether {

struct MaterialDef {
    const char* name;
    gpu::GpuMaterial m;
};
struct MaterialTable {
    std::vector<MaterialDef> defs;           // unique materials, for documentation and validation
    std::vector<gpu::GpuMaterial> gpu;       // archetype parts resolved to consecutive entries
    uint32_t base[ArchCount] = {};           // GpuArchetype.materialBase
    uint32_t parts[ArchCount] = {};
    uint32_t emissiveParts(int arch) const;  // bit per part drawn with AE_MAT_EMISSIVE
};
MaterialTable buildMaterials();

// Physical plausibility: albedo range, dielectric F0, metal reflectance, no unlit energy. Empty when clean.
std::vector<std::string> validateMaterials(const MaterialTable& t);

// Baked tileable detail (AE_TEX_*): per layer, per mip, RGBA8. Albedo is normalised to a mean of 0.5 so
// GpuMaterial.baseColor stays the calibrated average; alpha is height. The normal texture holds slope xy,
// roughness multiplier / 2 and cavity; slope variance lost to mipping is folded into roughness.
struct BakedTextures {
    uint32_t size = 0, mips = 0;
    std::vector<std::vector<uint8_t>> albedo, normal;  // [layer * mips + mip]
};
BakedTextures bakeMaterialTextures(uint32_t size, int threads);

std::vector<uint8_t> blueNoise64();  // 64 x 64 void-and-cluster ranks, R8

}  // namespace aether
