// GPU-driven culling. Three stages per view, no CPU readback:
//   CullCS     one group per batch: frustum, distance, small-size and Hi-Z tests, LOD choice with crossfade.
//              Appends candidates and counts them per bucket (archetype | lod | faded).
//   PrefixCS   turns bucket counts into offsets and compacted DrawIndexedIndirect arguments.
//   CompactCS  scatters the candidates into the per-view visible list the vertex shaders read.
// The main view runs twice: against last frame's Hi-Z, then the rejects against this frame's Hi-Z.
#include "instance.hlsli"

struct CullPush {
    uint view;
    uint batches;      // SRV, StructuredBuffer<GpuCullBatch>
    uint firstBatch;
    uint counters;     // UAV
    uint candidates;   // UAV
    uint occluded;     // UAV, uint2 per entry
    uint occludedCapacity;
    uint visible;      // UAV
    uint args;         // UAV
    uint drawCounts;   // UAV
    uint candidateBase;
};
AE_PUSH(CullPush, pc);
AE_BUFFER(GpuCullBatch, bufBatches)

void Stat(uint field, uint n) {
    RWBYTES(pc.counters).InterlockedAdd(pc.view * AE_CTR_STRIDE + AE_CTR_STATS + field * 4u, n);
}
static const uint kTested = 0, kFrustum = 1, kTiny = 2, kOccluded = 3, kVisible = 4, kTriangles = 5, kOverflow = 6, kDraws = 7;

struct Bounds { float3 c; float3 ax, ay, az; float radius; };

Bounds InstanceBounds(GpuInstance inst, GpuArchetype a, Xform x, float3 pos, float grow) {
    Bounds b;
    float3 h = a.boundsHalf * x.scale;
    h += float3(grow, grow, (a.flags & AE_ARCH_LENS) ? grow : 0.0);
    b.c = pos + RotateQ(x.rot, a.boundsCenter * x.scale);
    b.ax = RotateQ(x.rot, float3(h.x, 0, 0));
    b.ay = RotateQ(x.rot, float3(0, h.y, 0));
    b.az = RotateQ(x.rot, float3(0, 0, h.z));
    b.radius = length(h);
    return b;
}

bool InFrustum(ViewConstants v, Bounds b) {
    for (int i = 0; i < 6; ++i) {
        float3 n = v.frustum[i].xyz;
        float r = abs(dot(n, b.ax)) + abs(dot(n, b.ay)) + abs(dot(n, b.az));
        if (dot(n, b.c) + v.frustum[i].w < -r) return false;
    }
    return true;
}

// Conservative: projects all eight corners, picks the mip where the box spans at most 2x2 texels and
// compares the box's nearest depth with the farthest depth stored there.
bool Occluded(ViewConstants v, Bounds b) {
    float2 lo = 1e9, hi = -1e9;
    float nearest = 0;
    for (int i = 0; i < 8; ++i) {
        float3 p = b.c + ((i & 1) ? b.ax : -b.ax) + ((i & 2) ? b.ay : -b.ay) + ((i & 4) ? b.az : -b.az);
        float4 c = mul(v.occViewProj, float4(p, 1));
        if (c.w <= gFrame.nearZ) return false;  // crosses the near plane
        float2 uv = c.xy / c.w * 0.5 + 0.5;
        lo = min(lo, uv);
        hi = max(hi, uv);
        nearest = max(nearest, c.z / c.w);
    }
    // One render pixel of slack covers TAA jitter between the two frames.
    lo = saturate(lo - gFrame.invRenderSize);
    hi = saturate(hi + gFrame.invRenderSize);
    float2 size = (hi - lo) * v.hzbSize;
    uint mip = min(uint(ceil(log2(max(max(size.x, size.y), 1.0)))), v.hzbMips - 1u);
    uint2 dim = max(uint2(v.hzbSize) >> mip, 1u);
    uint2 a = min(uint2(lo * float2(dim)), dim - 1u), c = min(uint2(hi * float2(dim)), dim - 1u);
    Texture2D<float4> hzb = TEX2D(v.hzbSrv);
    float far4 = min(min(hzb.Load(int3(a, mip)).x, hzb.Load(int3(c.x, a.y, mip)).x), min(hzb.Load(int3(a.x, c.y, mip)).x, hzb.Load(int3(c, mip)).x));
    return nearest < far4;
}

void Append(ViewConstants v, uint instance, uint cell, uint archetype, uint lod, float fade, bool invert) {
    uint slot;
    RWBYTES(pc.counters).InterlockedAdd(pc.view * AE_CTR_STRIDE + AE_CTR_CANDIDATES, 1u, slot);
    if (slot >= v.visibleCapacity) { Stat(kOverflow, 1); return; }
    uint fade8 = uint(saturate(fade) * 255.0 + 0.5);
    uint faded = (fade8 < 255u || invert) ? 1u : 0u;
    uint packed = cell | (fade8 << 16) | (invert ? 1u << 24 : 0u) | (lod << 25);
    uint bucket = (archetype << 3) | (lod << 1) | faded;
    RWBYTES(pc.candidates).Store3((pc.candidateBase + slot) * AE_CANDIDATE_STRIDE, uint3(instance, packed, bucket));
    uint ignored;
    RWBYTES(pc.counters).InterlockedAdd(pc.view * AE_CTR_STRIDE + AE_CTR_BUCKET_COUNT + bucket * 4u, 1u, ignored);
}

[numthreads(AE_CULL_GROUP, 1, 1)]
void CullCS(uint3 gid : SV_GroupID, uint ti : SV_GroupIndex) {
    ViewConstants v = AE_BUF(bufViews, gFrame.bufViews)[pc.view];
    uint instance, cell;
    if (v.flags & AE_VF_LATE) {
        uint i = gid.x * AE_CULL_GROUP + ti;
        uint n = RWBYTES(pc.counters).Load(AE_VIEW_MAIN_EARLY * AE_CTR_STRIDE + AE_CTR_OCCLUDED);
        if (i >= min(n, pc.occludedCapacity)) return;
        uint2 e = RWBYTES(pc.occluded).Load2(i * 8u);
        instance = e.x;
        cell = e.y;
    } else {
        GpuCullBatch b = AE_BUF(bufBatches, pc.batches)[pc.firstBatch + gid.x];
        if (ti >= b.count) return;
        instance = b.firstInstance + ti;
        cell = b.cell;
    }
    GpuInstance inst = AE_BUF(bufInstances, gFrame.bufInstances)[instance];
    const uint archetype = InstArchetype(inst);
    GpuArchetype a = AE_BUF(bufArchetypes, gFrame.bufArchetypes)[archetype];
    if (!(a.category & v.categoryMask)) return;
    if ((v.flags & AE_VF_SHADOW) && (a.flags & AE_ARCH_NO_SHADOW)) return;
    Stat(kTested, 1);

    GpuCell c = AE_BUF(bufCells, gFrame.bufCells)[cell];
    Xform x = InstanceTransform(inst, c);
    const bool ortho = (v.flags & AE_VF_ORTHO) != 0;
    float3 centre = x.pos + RotateQ(x.rot, a.boundsCenter * x.scale);
    float dist = max(length(centre - v.eye), 0.01);
    // Tubes and lens quads are widened in the vertex shader, so their bounds grow by the same amount.
    float grow = (a.flags & (AE_ARCH_TUBE | AE_ARCH_LENS)) && !ortho ? 0.58 * (gFrame.neonMinPixels + 1.0) * dist / v.lodFactor : 0.0;
    Bounds b = InstanceBounds(inst, a, x, x.pos, grow);
    if (!InFrustum(v, b)) { Stat(kFrustum, 1); return; }

    float px = 2.0 * b.radius * v.lodFactor / (ortho ? 1.0 : dist);
    if (px < v.minPixels) { Stat(kTiny, 1); return; }
    // Distance fade over the last tenth of the draw distance, plus the fade-in of new cells.
    float maxD = min(a.maxDistance, v.maxDistance);
    float edge = max(dist - b.radius, 0.0);
    float fade = saturate((maxD - edge) / (0.1 * maxD)) * c.fadeIn;
    if (!(fade > 0.0)) { Stat(kTiny, 1); return; }

    if (v.flags & AE_VF_HIZ) {
        Bounds ob = b;
        if (!(v.flags & AE_VF_LATE)) ob = InstanceBounds(inst, a, x, x.prevPos, grow);
        if (Occluded(v, ob)) {
            if (v.flags & AE_VF_WRITE_OCCLUDED) {
                uint slot;
                RWBYTES(pc.counters).InterlockedAdd(pc.view * AE_CTR_STRIDE + AE_CTR_OCCLUDED, 1u, slot);
                if (slot < pc.occludedCapacity) RWBYTES(pc.occluded).Store2(slot * 8u, uint2(instance, cell));
                else Stat(kOverflow, 1);
            }
            Stat(kOccluded, 1);
            return;
        }
    }

    // LOD from projected size. Inside the fade band both LODs are drawn with complementary dither.
    float lodPx = px * exp2(-v.lodBias);
    uint lod = 0;
    while (lod + 1u < a.lodCount && lodPx < a.lodPixels[lod]) ++lod;
    Stat(kVisible, 1);
    if (v.fadeBand <= 0.0) {
        if (fade > 0.5) Append(v, instance, cell, archetype, lod, 1.0, false);
        return;
    }
    if (fade < 1.0) { Append(v, instance, cell, archetype, lod, fade, false); return; }
    float next = lod + 1u < a.lodCount ? a.lodPixels[lod] : 0.0;
    float t = next > 0.0 ? saturate((lodPx - next) / (next * v.fadeBand)) : 1.0;  // 0 at the switch point
    if (t < 1.0) {
        Append(v, instance, cell, archetype, lod, t, false);
        Append(v, instance, cell, archetype, lod + 1u, t, true);
    } else {
        Append(v, instance, cell, archetype, lod, 1.0, false);
    }
}

// One group per view; the push constant holds the first view, the group id counts up from it.
[numthreads(1, 1, 1)]
void PrefixCS(uint3 gid : SV_GroupID) {
    const uint view = pc.view + gid.x, base = view * AE_CTR_STRIDE;
    ViewConstants v = AE_BUF(bufViews, gFrame.bufViews)[view];
    RWByteAddressBuffer ctr = RWBYTES(pc.counters);
    uint running = 0, triangles = 0;
    uint draws[AE_ARG_GROUPS] = {0, 0, 0};
    for (uint b = 0; b < AE_BUCKETS; ++b) {
        uint n = ctr.Load(base + AE_CTR_BUCKET_COUNT + b * 4u);
        ctr.Store(base + AE_CTR_BUCKET_CURSOR + b * 4u, running);
        if (n == 0u) continue;
        uint arch = b >> 3, lod = (b >> 1) & 3u;
        GpuMeshLod m = AE_BUF(bufMeshLods, gFrame.bufMeshLods)[arch * AE_MAX_LODS + lod];
        uint group = (AE_BUF(bufArchetypes, gFrame.bufArchetypes)[arch].flags & AE_ARCH_TRANSPARENT) ? 2u : (b & 1u);
        uint slot = draws[group]++;
        if (slot < AE_ARGS_PER_GROUP) {
            uint at = ((view * AE_ARG_GROUPS + group) * AE_ARGS_PER_GROUP + slot) * 20u;
            RWBYTES(pc.args).Store4(at, uint4(m.indexCount, n, m.firstIndex, 0u));
            RWBYTES(pc.args).Store(at + 16u, v.visibleOffset + running);
        } else ctr.Store(base + AE_CTR_STATS + kOverflow * 4u, 1u);
        running += n;
        triangles += n * m.triangleCount;
    }
    [unroll] for (uint g = 0; g < AE_ARG_GROUPS; ++g)
        RWBYTES(pc.drawCounts).Store((view * AE_ARG_GROUPS + g) * 4u, min(draws[g], AE_ARGS_PER_GROUP));
    uint candidates = min(ctr.Load(base + AE_CTR_CANDIDATES), v.visibleCapacity);
    uint occluded = min(ctr.Load(base + AE_CTR_OCCLUDED), pc.occludedCapacity);
    ctr.Store(base + AE_CTR_CANDIDATES, candidates);
    ctr.Store3(base + AE_CTR_COMPACT_ARGS, uint3((candidates + 63u) / 64u, 1, 1));
    ctr.Store3(base + AE_CTR_LATE_ARGS, uint3((occluded + AE_CULL_GROUP - 1u) / AE_CULL_GROUP, 1, 1));
    ctr.Store(base + AE_CTR_STATS + kTriangles * 4u, triangles);
    ctr.Store(base + AE_CTR_STATS + kDraws * 4u, draws[0] + draws[1] + draws[2]);
}

[numthreads(64, 1, 1)]
void CompactCS(uint3 id : SV_DispatchThreadID) {
    const uint base = pc.view * AE_CTR_STRIDE;
    if (id.x >= RWBYTES(pc.counters).Load(base + AE_CTR_CANDIDATES)) return;
    ViewConstants v = AE_BUF(bufViews, gFrame.bufViews)[pc.view];
    uint3 c = RWBYTES(pc.candidates).Load3((pc.candidateBase + id.x) * AE_CANDIDATE_STRIDE);
    uint slot;
    RWBYTES(pc.counters).InterlockedAdd(base + AE_CTR_BUCKET_CURSOR + c.z * 4u, 1u, slot);
    RWBYTES(pc.visible).Store2((v.visibleOffset + slot) * 8u, c.xy);
}
