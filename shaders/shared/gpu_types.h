// Structures shared verbatim by C++ and HLSL. This file is the contract described in docs/02 and docs/03.
// Rules: every struct is a multiple of 16 bytes and no member straddles a 16-byte row, so the layout is the
// same under D3D cbuffer packing, std430 and C++. The sizes are static_asserted below.
#ifndef AETHER_GPU_TYPES_H
#define AETHER_GPU_TYPES_H

#ifdef __cplusplus
#include "core/math.h"
namespace aether::gpu {
using uint = uint32_t;
using float2 = Vec2;
using float3 = Vec3;
using float4 = Vec4;
using float4x4 = Mat4;
struct uint2 { uint x, y; };
struct uint4 { uint x, y, z, w; };
#define AE_CHECK_SIZE(T, n) static_assert(sizeof(T) == (n), #T " size drifted from the shader contract")
#else
#define AE_CHECK_SIZE(T, n)
#endif

// --- Limits ----------------------------------------------------------------------------------------
#define AE_CULL_GROUP 64          // instances per cull workgroup
#define AE_MAX_ARCHETYPES 64
#define AE_MAX_LODS 4
#define AE_BUCKETS 512            // archetype(6) | lod(2) | faded(1)
#define AE_ARG_GROUPS 3           // indirect-arg ranges, one per PSO: solid, faded, transparent
#define AE_ARGS_PER_GROUP 256
#define AE_MAX_LIGHTS 256
#define AE_LIGHT_WORDS 8
#define AE_CLUSTER_X 32
#define AE_CLUSTER_Y 18
#define AE_CLUSTER_Z 24
#define AE_CLUSTER_NEAR 0.5f      // metres; depth slices are exponential between these
#define AE_CLUSTER_FAR 700.0f
#define AE_MAX_BEAMS 4            // orbital searchlight discs
#define AE_MAX_FOG_VOLUMES 64
#define AE_CASCADES 3
#define AE_MAX_SPOT_SHADOWS 4
#define AE_MAX_PLANES 4
#define AE_LITE_LIGHTS 16         // lights evaluated per pixel in planar and probe views

// Cull/raster views. Each owns a slice of the visible list, indirect args and counters.
#define AE_VIEW_MAIN_EARLY 0
#define AE_VIEW_MAIN_LATE 1
#define AE_VIEW_PLANAR0 2
#define AE_VIEW_CSM0 4
#define AE_VIEW_SPOT0 7
#define AE_VIEW_PROBE0 11
#define AE_VIEW_COUNT 17

// Per-view counter block written by the cull shaders, byte offsets.
#define AE_CTR_BUCKET_COUNT 0u     // uint[AE_BUCKETS]
#define AE_CTR_BUCKET_CURSOR 2048u // uint[AE_BUCKETS], prefix sum, then the scatter cursor
#define AE_CTR_CANDIDATES 4096u
#define AE_CTR_OCCLUDED 4100u
#define AE_CTR_COMPACT_ARGS 4112u  // VkDispatchIndirectCommand
#define AE_CTR_LATE_ARGS 4128u     // VkDispatchIndirectCommand
#define AE_CTR_STATS 4160u         // GpuCullStats
#define AE_CTR_STRIDE 4352u
#define AE_CANDIDATE_STRIDE 12u    // instance, packed, bucket

// Instance flags, stored in GpuInstance.state bits 24..31
#define AE_INST_FLICKER_MASK 0x07u  // flicker class, see AE_FLICKER_*
#define AE_INST_TRAFFIC 0x08u       // moves along the cell's lane, position is a pure function of time
#define AE_INST_CROWD 0x10u         // walk cycle in the vertex shader
#define AE_INST_BOB 0x20u           // hover bob

#define AE_FLICKER_STEADY 0
#define AE_FLICKER_BUZZ 1    // mains hum plus rare dropouts
#define AE_FLICKER_BROKEN 2  // long dropouts, restrikes
#define AE_FLICKER_STROBE 3  // drone strobe, 40 ms pulse
#define AE_FLICKER_BREATHE 4

// Archetype flags
#define AE_ARCH_TRANSPARENT 0x1u
#define AE_ARCH_TUBE 0x2u       // neon tube: minimum pixel width with flux conservation
#define AE_ARCH_NO_SHADOW 0x4u
#define AE_ARCH_DAMAGE 0x8u     // archetype + 1 and + 2 are the damaged and destroyed variants
#define AE_ARCH_LENS 0x20u       // has lens quads; set by the renderer from the material table
#define AE_ARCH_OCCLUDER 0x10u

// Category bits, matched against ViewConstants.categoryMask
#define AE_CAT_STRUCTURE 0x01u
#define AE_CAT_PROP 0x02u
#define AE_CAT_DEBRIS 0x04u
#define AE_CAT_CROWD 0x08u
#define AE_CAT_TRAFFIC 0x10u
#define AE_CAT_EMISSIVE 0x20u
#define AE_CAT_GROUND 0x40u

// View flags
#define AE_VF_HIZ 0x1u
#define AE_VF_SHADOW 0x2u
#define AE_VF_ORTHO 0x4u
#define AE_VF_CLIP 0x8u
#define AE_VF_LATE 0x10u         // reads the occluded list instead of the batch list
#define AE_VF_WRITE_OCCLUDED 0x20u
#define AE_VF_STATIC_ONLY 0x40u    // CPU side: moving objects are left out of the batch list

// Material shader classes
#define AE_MAT_GENERIC 0
#define AE_MAT_FACADE 1
#define AE_MAT_GROUND 2
#define AE_MAT_SIGN 3
#define AE_MAT_NEON 4
#define AE_MAT_PAINT 5
#define AE_MAT_EMISSIVE 6
#define AE_MAT_GLASS 7

#define AE_FACADE_CONCRETE 0
#define AE_FACADE_GLASS 1
#define AE_FACADE_INDUSTRIAL 2
#define AE_FACADE_PODIUM 3
#define AE_FACADE_BRIDGE 4
#define AE_GROUND_ROAD 0
#define AE_GROUND_PAVING 1
#define AE_GROUND_PLAZA 2
#define AE_GROUND_DECK 3
#define AE_GROUND_LOBBY 4
#define AE_SIGN_PANEL 0
#define AE_SIGN_HOLO 1

// Baked material layers (src/render/material_bake.cpp)
#define AE_TEX_ASPHALT 0
#define AE_TEX_CONCRETE 1
#define AE_TEX_METAL 2
#define AE_TEX_CARBON 3
#define AE_TEX_PAVING 4
#define AE_TEX_FABRIC 5
#define AE_TEX_DECK 6
#define AE_TEX_WEATHER 7
#define AE_TEX_LAYERS 8

#define AE_LIGHT_POINT 0
#define AE_LIGHT_SPOT 1
#define AE_LIGHT_RECT 2

// Light flags
#define AE_LF_VISIBLE_SOURCE 0x1u  // emissive geometry is rendered, so reflections already contain it
#define AE_LF_FOG 0x2u             // contributes to volumetric scattering

// Bindless sampler slots
#define AE_SAMP_LINEAR_CLAMP 0
#define AE_SAMP_LINEAR_WRAP 1
#define AE_SAMP_POINT_CLAMP 2
#define AE_SAMP_ANISO_WRAP 3
#define AE_SAMP_SHADOW 4
#define AE_SAMPLER_COUNT 5

// --- Instance stream (32 bytes per instance) -------------------------------------------------------
struct GpuInstance {
    float3 position;     // relative to the cell origin, metres
    uint rotation;       // smallest-three quaternion, 10:10:10:2
    uint scaleXY;        // 2 x float16
    uint scaleZArch;     // float16 | archetype << 16
    uint tintEmissive;   // RGB tint (gamma 2) | emissive code: 0 = off, else exp2((code - 128) / 16)
    uint state;          // wetness mask 8 | damage 8 | flicker phase 8 | AE_INST_* flags 8
};
AE_CHECK_SIZE(GpuInstance, 32);

struct GpuCell {
    float3 originRel;    // cell origin minus camera, rebuilt on the CPU in double precision every frame
    float fadeIn;        // 0..1 dithered fade after streaming in
    float3 animDir;      // lane direction for AE_INST_TRAFFIC / AE_INST_CROWD instances
    float animSpeed;     // m/s
    float animLength;    // lane wrap length, metres
    float animAxisLo;    // lane start along animDir, relative to the cell origin
    float animOffset;    // fmod(speed * time, length), computed on the CPU in double precision
    float animPrevOffset;// offset of the previous frame, not wrapped relative to animOffset
};
AE_CHECK_SIZE(GpuCell, 48);

struct GpuCullBatch {
    uint firstInstance;
    uint count;          // <= AE_CULL_GROUP
    uint cell;
    uint pad0;
};
AE_CHECK_SIZE(GpuCullBatch, 16);

struct GpuVisible {
    uint instance;
    uint packed;         // cell 16 | fade 8 | invert 1 | lod 2
};

struct GpuArchetype {
    float3 boundsCenter;
    float pad0;
    float3 boundsHalf;
    float maxDistance;
    float4 lodPixels;    // projected diameter below which LOD i hands over to LOD i+1
    uint lodCount;
    uint flags;
    uint category;
    uint materialBase;   // material = materialBase + vertex part id
};
AE_CHECK_SIZE(GpuArchetype, 64);

struct GpuMeshLod {
    uint indexCount;
    uint firstIndex;
    uint vertexOffset;
    uint triangleCount;
};
AE_CHECK_SIZE(GpuMeshLod, 16);

struct GpuVertex {
    uint positionXY;     // 2 x snorm16 inside the archetype bounds
    uint positionZPart;  // snorm16 | part id 4 | limb id 4 | baked occlusion 8
    uint normal;         // octahedral, 2 x snorm16
    uint uv;             // 2 x float16
};
// Limb id of lens quads. Their four vertices share the emitter's centre; uv holds two half extents as float16,
// normal the third plus the corner number << 16. The vertex shader builds the quad (LensCorner in instance.hlsli).
#define AE_LIMB_LENS 15u
AE_CHECK_SIZE(GpuVertex, 16);

// --- Material parameter contract (docs/03) ---------------------------------------------------------
struct GpuMaterial {
    float3 baseColor;    // linear; dielectric albedo, or F0 for metals
    float roughness;     // perceptual
    float metallic;
    float f0;            // dielectric normal-incidence reflectance
    float coat;          // clear-coat weight
    float coatRoughness;
    uint shaderClass;    // AE_MAT_*
    uint textureLayer;   // layer in the baked material arrays
    float uvScale;       // texture repeats per metre
    float normalStrength;
    float heightScale;   // metres of parallax depth, 0 = off
    float porosity;      // 0 sealed .. 1 fully absorbent
    float soot;          // soot overlay amount
    float oxide;         // oxide / rust overlay amount
    float3 emissiveColor;
    float emissiveNits;  // cd/m^2 before instance scale and flicker
    float drip;          // vertical rain sheeting on walls
    float flake;         // paint flake amount
    float grime;
    uint variant;        // meaning depends on the shader class, see AE_FACADE_* and AE_GROUND_*
};
AE_CHECK_SIZE(GpuMaterial, 96);

struct GpuLight {
    float3 position;     // camera relative
    float range;
    float3 color;        // cd (point, spot) or cd/m^2 (rect)
    uint type;
    float3 dir;          // emission direction for spot and rect
    float cosOuter;
    float3 axisU;        // rect half extent
    float cosInner;
    float3 axisV;        // rect half extent
    float sourceRadius;
    uint shadowIndex;    // 0xffffffff = unshadowed
    uint flags;
    float fogScale;
    float pad0;
};
AE_CHECK_SIZE(GpuLight, 96);

struct GpuPlane {
    float4x4 reflViewProj; // camera-relative world -> reflection clip
    float4 plane;          // camera relative, dot(n, p) + d = 0
    float3 center;
    float boundsFade;
    float3 axisU;
    float halfU;
    float3 axisV;
    float halfV;
    float roughnessCutoff;
    float strength;
    uint slice;            // reflection array layer, 0xffffffff when culled
    uint kind;
    float2 uvScale;        // used part of the reflection target; the governor shrinks it at run time
    float guard;           // guard-band width in UV on each side, the edge fade lives inside it
    float resScale;        // reflection texels per main-view pixel
};
AE_CHECK_SIZE(GpuPlane, 160);

struct GpuFogVolume {
    float3 position;       // camera relative
    float radius;
    float height;
    float density;         // extinction at the core, 1/m
    float2 pad0;
};
AE_CHECK_SIZE(GpuFogVolume, 32);

struct ViewConstants {
    float4x4 viewProj;     // raster matrix; jittered for the main view
    float4x4 occViewProj;  // matrix the bound Hi-Z was rendered with
    float4 frustum[6];
    float4 clipPlane;
    float3 eye;            // camera relative
    float lodFactor;       // projected pixels = diameter * lodFactor / distance (perspective)
    float minPixels;
    float maxDistance;
    float lodBias;
    float fadeBand;
    uint flags;
    uint categoryMask;
    uint visibleOffset;
    uint visibleCapacity;
    float2 hzbSize;
    uint hzbSrv;
    uint hzbMips;
};
AE_CHECK_SIZE(ViewConstants, 304);

struct GpuCullStats {
    uint tested;
    uint frustum;
    uint tiny;
    uint occluded;
    uint visible;
    uint triangles;
    uint overflow;
    uint draws;
};
AE_CHECK_SIZE(GpuCullStats, 32);

// VkDrawIndexedIndirectCommand / D3D12_DRAW_INDEXED_ARGUMENTS
struct DrawArgs {
    uint indexCount;
    uint instanceCount;
    uint firstIndex;
    uint vertexOffset;
    uint firstInstance;
};

struct FrameConstants {
    float4x4 viewProj;       // camera-relative world -> clip, unjittered
    float4x4 viewProjJit;    // jittered
    float4x4 invViewProj;    // inverse of the jittered matrix
    float4x4 prevViewProj;   // CURRENT camera-relative world -> previous clip, unjittered
    float4x4 view;           // camera-relative world -> view (rotation only)

    float3 cameraPos;        // world position, used only for procedural patterns
    float time;
    float3 cameraDelta;      // camera position minus previous camera position
    float deltaTime;         // wall clock, also while the world is paused
    float3 cameraFwd;
    float prevTime;

    float2 renderSize;
    float2 invRenderSize;
    float2 outputSize;
    float2 invOutputSize;
    float2 jitter;           // NDC
    float2 pad0;
    float2 tanHalfFov;
    float nearZ;
    float preExposure;       // scene-linear nits -> stored value; 1.0 is display white

    float prevPreExposure;
    float pad1;
    uint frameIndex;
    uint debugView;

    float rainRate;          // mm/h
    float wetness;           // 0..1 absorbed film
    float puddleLevel;       // 0..1 flood level
    float rippleStrength;

    float3 windDir;
    float windSpeed;

    float3 fogAlbedo;
    float fogDensity;        // extinction at base height, 1/m
    float fogHeightFalloff;  // 1/m
    float fogBaseHeight;     // m
    float smogDensity;       // extinction of the inversion layer
    float smogHeight;        // centre of the inversion layer, m
    float smogThickness;
    float phaseG1;
    float phaseG2;
    float phaseBlend;

    float fogNear;
    float fogFar;
    float fogDepthExp;
    float fogHistory;
    uint fogX;
    uint fogY;
    uint fogZ;
    uint fogFlags;           // 1 = history valid, 2 = clamp, 4 = enabled
    float3 fogJitter;        // sub-froxel offset, -0.5..0.5
    float fogDither;

    float3 sunDir;           // towards the light
    float sunLux;            // inside a beam
    float3 sunColor;
    float skyNits;           // zenith glow
    float4 beams[AE_MAX_BEAMS]; // camera-relative xy where the beam axis meets world z = 0, radius, intensity
    float sunAmbient;        // light level outside the beams, fraction of sunLux
    float cloudCover;
    uint beamCount;
    uint fogVolumeCount;

    float4x4 cascadeViewProj[AE_CASCADES];
    float4 cascadeSplits;    // view-space far distance of each cascade
    float4 cascadeTexel;     // world-space texel size of each cascade
    float4x4 spotViewProj[AE_MAX_SPOT_SHADOWS];

    uint lightCount;
    uint planeCount;
    uint materialFlags;      // 1 = POM, 2 = wetness
    uint reflectionFlags;    // 1 = SSR, 2 = probe

    float pomSteps;
    float pomDistance;
    float rippleFadePixels;
    float neonMinPixels;

    float ssrSteps;
    float ssrMaxRoughness;
    float ssrThickness;
    float ssrMaxDistance;

    float planarMaxDistance;
    float planarDistanceFade;
    float planarEdgeFade;
    float planarDistort;
    float planarBlur;
    float planarMips;
    float probeMips;
    float aoRadius;

    float3 probePos;         // capture point, camera relative
    float heat;              // 0..5 pursuit level
    float3 probeHalf;        // parallax box half extent
    float speedKmh;

    // Bindless indices
    uint bufInstances;
    uint bufCells;
    uint bufArchetypes;
    uint bufMeshLods;
    uint bufVertices;
    uint bufMaterials;
    uint bufVisible;
    uint bufViews;
    uint bufLights;
    uint bufClusters;
    uint bufPlanes;
    uint bufSH;
    uint bufLiteLights;
    uint texMatAlbedo;       // sRGB rgb, height in alpha
    uint texMatNormal;       // normal xy, roughness, cavity
    uint texNoise;           // 64x64 void-and-cluster blue noise
    uint texShadow;
    uint texSpotShadow;
    uint texProbe;
    uint texPlanar;
    uint texFogIntegrated;
    uint texFogScatter;
    uint bufFogVolumes;
};

#ifdef __cplusplus
}  // namespace aether::gpu
#endif
#endif
