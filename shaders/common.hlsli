// Bindless access, frame constants and small maths helpers. Compiles for Vulkan (SPIR-V, descriptor
// arrays) and D3D12 (DXIL, SM 6.6 ResourceDescriptorHeap) from the same source; only this file differs.
#ifndef AETHER_COMMON_HLSLI
#define AETHER_COMMON_HLSLI

#include "shared/gpu_types.h"
#include "shared/flicker.h"

static const float PI = 3.14159265358979;
static const uint AE_INVALID = 0xffffffffu;

#ifdef __spirv__

[[vk::binding(0, 0)]] Texture2D<float4> gTex2D[];
[[vk::binding(0, 0)]] Texture2DArray<float4> gTex2DArray[];
[[vk::binding(0, 0)]] Texture3D<float4> gTex3D[];
[[vk::binding(0, 0)]] TextureCube<float4> gTexCube[];
[[vk::binding(1, 0)]] [[vk::image_format("unknown")]] RWTexture2D<float4> gRW2D[];
[[vk::binding(1, 0)]] [[vk::image_format("unknown")]] RWTexture2DArray<float4> gRW2DArray[];
[[vk::binding(1, 0)]] [[vk::image_format("unknown")]] RWTexture3D<float4> gRW3D[];
[[vk::binding(2, 0)]] ByteAddressBuffer gBytes[];
[[vk::binding(2, 0)]] RWByteAddressBuffer gRWBytes[];
[[vk::binding(3, 0)]] SamplerState gSampler[AE_SAMPLER_COUNT];
[[vk::binding(3, 0)]] SamplerComparisonState gSamplerCmp[AE_SAMPLER_COUNT];
[[vk::binding(0, 1)]] ConstantBuffer<FrameConstants> gFrame;

#define TEX2D(i) gTex2D[i]
#define TEX2DARRAY(i) gTex2DArray[i]
#define TEX3D(i) gTex3D[i]
#define TEXCUBE(i) gTexCube[i]
#define RW2D(i) gRW2D[i]
#define RW2DARRAY(i) gRW2DArray[i]
#define RW3D(i) gRW3D[i]
#define BYTES(i) gBytes[i]
#define RWBYTES(i) gRWBytes[i]
#define SAMP(i) gSampler[i]
#define SAMPCMP(i) gSamplerCmp[i]
#define AE_BUFFER(T, name) [[vk::binding(2, 0)]] StructuredBuffer<T> name##Heap[];
#define AE_BUF(name, i) name##Heap[i]
#define AE_PUSH(T, name) [[vk::push_constant]] T name
// DXC maps SV_InstanceID to InstanceIndex, which already includes firstInstance.
#define AE_VS_INSTANCE uint aeInstance : SV_InstanceID
#define AE_INSTANCE_INDEX aeInstance

#else  // D3D12, shader model 6.8 for SV_StartInstanceLocation

ConstantBuffer<FrameConstants> gFrame : register(b0, space1);
Texture2D<float4> TEX2D(uint i) { Texture2D<float4> r = ResourceDescriptorHeap[i]; return r; }
Texture2DArray<float4> TEX2DARRAY(uint i) { Texture2DArray<float4> r = ResourceDescriptorHeap[i]; return r; }
Texture3D<float4> TEX3D(uint i) { Texture3D<float4> r = ResourceDescriptorHeap[i]; return r; }
TextureCube<float4> TEXCUBE(uint i) { TextureCube<float4> r = ResourceDescriptorHeap[i]; return r; }
RWTexture2D<float4> RW2D(uint i) { RWTexture2D<float4> r = ResourceDescriptorHeap[i]; return r; }
RWTexture2DArray<float4> RW2DARRAY(uint i) { RWTexture2DArray<float4> r = ResourceDescriptorHeap[i]; return r; }
RWTexture3D<float4> RW3D(uint i) { RWTexture3D<float4> r = ResourceDescriptorHeap[i]; return r; }
ByteAddressBuffer BYTES(uint i) { ByteAddressBuffer r = ResourceDescriptorHeap[i]; return r; }
RWByteAddressBuffer RWBYTES(uint i) { RWByteAddressBuffer r = ResourceDescriptorHeap[i]; return r; }
SamplerState SAMP(uint i) { SamplerState r = SamplerDescriptorHeap[i]; return r; }
SamplerComparisonState SAMPCMP(uint i) { SamplerComparisonState r = SamplerDescriptorHeap[i]; return r; }
#define AE_BUFFER(T, name) StructuredBuffer<T> name##Get(uint i) { StructuredBuffer<T> r = ResourceDescriptorHeap[i]; return r; }
#define AE_BUF(name, i) name##Get(i)
#define AE_PUSH(T, name) ConstantBuffer<T> name : register(b0, space0)
#define AE_VS_INSTANCE uint aeInstance : SV_InstanceID, uint aeStart : SV_StartInstanceLocation
#define AE_INSTANCE_INDEX (aeInstance + aeStart)

#endif

AE_BUFFER(GpuInstance, bufInstances)
AE_BUFFER(GpuCell, bufCells)
AE_BUFFER(GpuArchetype, bufArchetypes)
AE_BUFFER(GpuMeshLod, bufMeshLods)
AE_BUFFER(GpuVertex, bufVertices)
AE_BUFFER(GpuMaterial, bufMaterials)
AE_BUFFER(GpuVisible, bufVisible)
AE_BUFFER(GpuLight, bufLights)
AE_BUFFER(GpuPlane, bufPlanes)
AE_BUFFER(GpuFogVolume, bufFogVolumes)
AE_BUFFER(ViewConstants, bufViews)
AE_BUFFER(float4, bufFloat4)

// --- Maths -----------------------------------------------------------------------------------------
float Sq(float x) { return x * x; }
float Pow5(float x) { float x2 = x * x; return x2 * x2 * x; }
float Luma(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }
// Pre-exposed luminance (1 = display white) of the brightest emitters on purpose: neon 40-110, headlights 260.
// Reflection filters treat only what lies above it as fireflies; the usual 1 / (1 + L) weight would remove
// one-pixel neon from every screen-space reflection.
static const float kHotWhite = 250.0;
float Max3(float3 c) { return max(c.x, max(c.y, c.z)); }
float3 SafeNormalize(float3 v) { return v * rsqrt(max(dot(v, v), 1e-12)); }

float3 RotateQ(float4 q, float3 v) {
    float3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}
float3 InvRotateQ(float4 q, float3 v) { return RotateQ(float4(-q.xyz, q.w), v); }

float4 UnpackQuat(uint v) {
    const float s = 0.70710678;
    float3 c = (float3(v & 1023u, (v >> 10) & 1023u, (v >> 20) & 1023u) / 1022.0 * 2.0 - 1.0) * s;
    float w = sqrt(saturate(1.0 - dot(c, c)));
    uint big = v >> 30;
    return big == 0 ? float4(w, c.x, c.y, c.z) : big == 1 ? float4(c.x, w, c.y, c.z) : big == 2 ? float4(c.x, c.y, w, c.z) : float4(c, w);
}
float2 UnpackSnorm2(uint v) { return max(float2(int2(v << 16, v) >> 16) / 32767.0, -1.0); }
float3 OctDecode(float2 e) {
    float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
    float t = saturate(-n.z);
    n.xy += select(n.xy >= 0.0, -t, t);
    return normalize(n);
}
float2 OctEncode(float3 n) {
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    float2 s = select(n.xy >= 0.0, 1.0, -1.0);
    return n.z >= 0 ? n.xy : (1.0 - abs(n.yx)) * s;
}
// 10-bit octahedral with an exactly representable zero, so a flat puddle stores a perfectly vertical normal.
// Half-resolution passes trace one of the four full-resolution pixels per texel, a different one each frame.
uint2 HalfResOffset() { return uint2(gFrame.frameIndex & 1u, (gFrame.frameIndex >> 1) & 1u); }
float2 EncodeNormal10(float3 n) { return (round(OctEncode(n) * 511.0) + 511.0) / 1023.0; }
float3 DecodeNormal10(float2 e) { return OctDecode((round(e * 1023.0) - 511.0) / 511.0); }

float3x3 BasisFromNormal(float3 n) {  // Duff et al. 2017
    float s = n.z >= 0 ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z), b = n.x * n.y * a;
    return float3x3(float3(1.0 + s * n.x * n.x * a, s * b, -s * n.x), float3(b, s + n.y * n.y * a, -n.y), n);
}

// --- Camera ----------------------------------------------------------------------------------------
float LinearDepth(float ndcZ) { return gFrame.nearZ / max(ndcZ, 1e-7); }  // infinite reverse-Z
float2 UvToNdc(float2 uv) { return uv * 2.0 - 1.0; }
float3 PosFromDepth(float2 uv, float ndcZ) {
    float4 p = mul(gFrame.invViewProj, float4(UvToNdc(uv), max(ndcZ, 1e-7), 1.0));
    return p.xyz / p.w;
}
float3 ViewRay(float2 uv) {  // unnormalised, view depth 1
    float4 p = mul(gFrame.invViewProj, float4(UvToNdc(uv), gFrame.nearZ, 1.0));
    return p.xyz / p.w;
}
float3 WorldPos(float3 posRel) { return posRel + gFrame.cameraPos; }

// --- Noise -----------------------------------------------------------------------------------------
float InterleavedGradientNoise(float2 p, uint frame) {
    p += 5.588238 * float(frame & 63u);
    return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
}
// 64x64 void-and-cluster tile, rotated by the golden ratio each frame.
float BlueNoise(uint2 p, uint frame) {
    float n = TEX2D(gFrame.texNoise).Load(int3(p & 63u, 0)).x;
    return frac(n + float(frame & 63u) * 0.61803399);
}
float Hash11(float p) { p = frac(p * 0.1031); p *= p + 33.33; p *= p + p; return frac(p); }
float Hash21(float2 p) { float3 q = frac(p.xyx * 0.1031); q += dot(q, q.yzx + 33.33); return frac((q.x + q.y) * q.z); }
float2 Hash22(float2 p) { float3 q = frac(p.xyx * float3(0.1031, 0.1030, 0.0973)); q += dot(q, q.yzx + 33.33); return frac((q.xx + q.yz) * q.zy); }
float Hash31(float3 p) { p = frac(p * 0.1031); p += dot(p, p.zyx + 31.32); return frac((p.x + p.y) * p.z); }
float2 Fade(float2 t) { return t * t * (3.0 - 2.0 * t); }
float ValueNoise(float2 p) {
    float2 i = floor(p), f = Fade(frac(p));
    return lerp(lerp(Hash21(i), Hash21(i + float2(1, 0)), f.x), lerp(Hash21(i + float2(0, 1)), Hash21(i + float2(1, 1)), f.x), f.y);
}
float ValueNoise3(float3 p) {
    float3 i = floor(p), f = frac(p);
    f = f * f * (3.0 - 2.0 * f);
    float4 a = float4(Hash31(i), Hash31(i + float3(1, 0, 0)), Hash31(i + float3(0, 1, 0)), Hash31(i + float3(1, 1, 0)));
    float4 b = float4(Hash31(i + float3(0, 0, 1)), Hash31(i + float3(1, 0, 1)), Hash31(i + float3(0, 1, 1)), Hash31(i + float3(1, 1, 1)));
    float4 m = lerp(a, b, f.z);
    float2 n = lerp(m.xz, m.yw, f.x);
    return lerp(n.x, n.y, f.y);
}
float Fbm(float2 p, int octaves) {
    float s = 0, a = 0.5, t = 0;
    for (int i = 0; i < octaves; ++i) { s += a * ValueNoise(p); t += a; p = p * 2.03 + 17.1; a *= 0.5; }
    return s / t;
}

// --- Analytic anti-aliasing for procedural patterns ------------------------------------------------
// Box-filtered pulse of width w centred in a unit cell; `fw` is the filter width in cells.
float FilteredPulse(float x, float lo, float hi, float fw) {
    fw = max(fw, 1e-4);
    float a = x - 0.5 * fw, b = x + 0.5 * fw;
    float ia = floor(a) * (hi - lo) + clamp(frac(a), lo, hi) - lo, ib = floor(b) * (hi - lo) + clamp(frac(b), lo, hi) - lo;
    return saturate((ib - ia) / fw);
}
float AaStep(float edge, float x, float fw) { return saturate((x - edge) / max(fw, 1e-5) + 0.5); }

#endif
