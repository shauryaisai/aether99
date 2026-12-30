// Clustered light assignment: 32 x 18 x 24 view-space froxels, one 256-bit mask each. Conservative
// sphere-versus-box test, plus a cone test for spots.
#include "lighting.hlsli"

struct ClusterPush { uint dst; };
AE_PUSH(ClusterPush, pc);

float SliceNear(uint z) { return z == 0u ? 0.0 : AE_CLUSTER_NEAR * exp2(float(z) / float(AE_CLUSTER_Z) * log2(AE_CLUSTER_FAR / AE_CLUSTER_NEAR)); }
float SliceFar(uint z) { return z + 1u == AE_CLUSTER_Z ? 1e5 : AE_CLUSTER_NEAR * exp2(float(z + 1u) / float(AE_CLUSTER_Z) * log2(AE_CLUSTER_FAR / AE_CLUSTER_NEAR)); }

[numthreads(4, 3, 4)]
void MainCS(uint3 id : SV_DispatchThreadID) {
    if (any(id >= uint3(AE_CLUSTER_X, AE_CLUSTER_Y, AE_CLUSTER_Z))) return;
    float2 a = float2(id.xy) / float2(AE_CLUSTER_X, AE_CLUSTER_Y) * 2.0 - 1.0;
    float2 b = float2(id.xy + 1u) / float2(AE_CLUSTER_X, AE_CLUSTER_Y) * 2.0 - 1.0;
    a = (a - gFrame.jitter) * gFrame.tanHalfFov;
    b = (b - gFrame.jitter) * gFrame.tanHalfFov;
    float n = SliceNear(id.z), f = SliceFar(id.z);
    float3 lo = float3(min(a * n, a * f), n), hi = float3(max(b * n, b * f), f);
    float3 centre = (lo + hi) * 0.5;
    float radius = length(hi - centre);

    uint mask[AE_LIGHT_WORDS];
    [unroll] for (uint w = 0; w < AE_LIGHT_WORDS; ++w) mask[w] = 0;
    for (uint i = 0; i < gFrame.lightCount; ++i) {
        GpuLight l = AE_BUF(bufLights, gFrame.bufLights)[i];
        float3 p = mul((float3x3)gFrame.view, l.position);
        float3 d = p - clamp(p, lo, hi);
        if (dot(d, d) > l.range * l.range) continue;
        if (l.type == AE_LIGHT_SPOT) {
            float3 dir = mul((float3x3)gFrame.view, l.dir), v = centre - p;
            float along = dot(v, dir), len2 = dot(v, v);
            float sinO = sqrt(saturate(1.0 - l.cosOuter * l.cosOuter));
            float closest = l.cosOuter * sqrt(max(len2 - along * along, 0.0)) - along * sinO;
            if (closest > radius || along > radius + l.range || along < -radius) continue;
        } else if (l.type == AE_LIGHT_RECT) {
            float3 dir = mul((float3x3)gFrame.view, l.dir);
            if (dot(centre - p, dir) < -radius) continue;  // wholly behind the panel
        }
        mask[i >> 5] |= 1u << (i & 31u);
    }
    uint at = ((id.z * AE_CLUSTER_Y + id.y) * AE_CLUSTER_X + id.x) * AE_LIGHT_WORDS * 4u;
    RWBYTES(pc.dst).Store4(at, uint4(mask[0], mask[1], mask[2], mask[3]));
    RWBYTES(pc.dst).Store4(at + 16u, uint4(mask[4], mask[5], mask[6], mask[7]));
}
