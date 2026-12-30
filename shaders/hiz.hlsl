// Depth pyramids. The Hi-Z holds the FARTHEST depth of each cell (reverse-Z: minimum) for occlusion culling and lets
// reflection rays skip what they pass behind. With NEAREST the same code builds the pyramid of the nearest depth, which
// lets them skip what they pass in front of.
// Sizes are powers of two that fit in the render size, so every further mip is an exact 2:1 reduction and texel
// footprints never straddle.
#include "common.hlsli"

#ifdef NEAREST
float Reduce(float a, float b) { return max(a, b); }
static const float kStart = 0.0;
#else
float Reduce(float a, float b) { return min(a, b); }
static const float kStart = 1.0;
#endif

struct HizPush { uint src; uint dst; uint2 srcSize; uint2 dstSize; };
AE_PUSH(HizPush, pc);

[numthreads(8, 8, 1)]
void InitCS(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= pc.dstSize)) return;
    // Every source texel the destination texel touches, exactly: at most 3 x 3 for the Hi-Z (ratio 1 to 2) and
    // 5 x 5 for the nearest pyramid, which starts at half that size.
    uint2 lo = id.xy * pc.srcSize / pc.dstSize;
    uint2 hi = min(((id.xy + 1u) * pc.srcSize + pc.dstSize - 1u) / pc.dstSize, pc.srcSize);
    float d = kStart;
    for (uint y = lo.y; y < hi.y; ++y)
        for (uint x = lo.x; x < hi.x; ++x) d = Reduce(d, TEX2D(pc.src).Load(int3(x, y, 0)).x);
    RW2D(pc.dst)[id.xy] = d;
}

[numthreads(8, 8, 1)]
void DownCS(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= pc.dstSize)) return;
    int2 p = int2(id.xy) * 2, m = int2(pc.srcSize) - 1;
    Texture2D<float4> t = TEX2D(pc.src);
    float d = Reduce(Reduce(t.Load(int3(min(p, m), 0)).x, t.Load(int3(min(p + int2(1, 0), m), 0)).x),
                     Reduce(t.Load(int3(min(p + int2(0, 1), m), 0)).x, t.Load(int3(min(p + int2(1, 1), m), 0)).x));
    RW2D(pc.dst)[id.xy] = d;
}
