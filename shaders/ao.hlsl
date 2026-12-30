// Half-resolution horizon-based ambient occlusion (GTAO-style cosine-weighted integral, two slices) and
// a depth-aware 4x4 blur. Also writes the half-resolution depth used by the bilateral upsample.
#include "common.hlsli"

struct AoPush { uint depth; uint normal; uint src; uint dst; uint2 size; };
AE_PUSH(AoPush, pc);

float3 ViewPos(float2 uv) {
    float z = LinearDepth(TEX2D(pc.depth).SampleLevel(SAMP(AE_SAMP_POINT_CLAMP), uv, 0).x);
    return float3((UvToNdc(uv) - gFrame.jitter) * gFrame.tanHalfFov * z, z);
}

[numthreads(8, 8, 1)]
void TraceCS(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= pc.size)) return;
    int2 full = int2(id.xy * 2u);
    float2 uv = (float2(full) + 0.5) * gFrame.invRenderSize;
    float ndcZ = TEX2D(pc.depth).Load(int3(full, 0)).x;
    if (ndcZ <= 0.0) { RW2D(pc.dst)[id.xy] = float4(1, 65000.0, 0, 0); return; }
    float3 p = ViewPos(uv), V = normalize(-p);
    float3 N = mul((float3x3)gFrame.view, DecodeNormal10(TEX2D(pc.normal).Load(int3(full, 0)).xy));
    float radiusUv = 0.5 * gFrame.aoRadius / (p.z * gFrame.tanHalfFov.y);
    float2 aspect = float2(gFrame.renderSize.y * gFrame.invRenderSize.x, 1.0);
    radiusUv = min(radiusUv, 0.12);
    if (radiusUv * gFrame.renderSize.y < 1.5) { RW2D(pc.dst)[id.xy] = float4(1, p.z, 0, 0); return; }
    float noise = BlueNoise(id.xy, gFrame.frameIndex), noise2 = InterleavedGradientNoise(float2(id.xy) + 0.5, gFrame.frameIndex);
    const int kSlices = 2, kSteps = 4;
    float vis = 0;
    for (int s = 0; s < kSlices; ++s) {
        float phi = (float(s) + noise) * PI / float(kSlices);
        float2 dir;
        sincos(phi, dir.y, dir.x);
        float3 d3 = float3(dir, 0), ortho = d3 - dot(d3, V) * V, axis = normalize(cross(d3, V));
        float3 projN = N - axis * dot(N, axis);
        float projLen = length(projN);
        float signN = sign(dot(ortho, projN)), cosN = saturate(dot(projN, V) / max(projLen, 1e-4));
        float gamma = signN * acos(cosN);
        float2 h = float2(cos(gamma - PI * 0.5), cos(gamma + PI * 0.5));  // negative side, positive side
        for (int k = 0; k < kSteps; ++k) {
            float t = (float(k) + noise2) / float(kSteps);
            // Never closer than two pixels: a sample on the pixel itself reads as a false horizon.
            float2 off = dir * aspect * max(radiusUv * t * t, 2.0 * gFrame.invRenderSize.y);
            [unroll] for (int side = 0; side < 2; ++side) {
                float3 q = ViewPos(uv + (side == 0 ? -off : off)) - p;
                float len = length(q);
                float fall = saturate(1.0 - Sq(len / gFrame.aoRadius));
                float c = dot(q / max(len, 1e-4), V);
                if (side == 0) h.x = lerp(h.x, max(h.x, c), fall); else h.y = lerp(h.y, max(h.y, c), fall);
            }
        }
        float h0 = -acos(clamp(h.x, -1.0, 1.0)), h1 = acos(clamp(h.y, -1.0, 1.0));
        h0 = gamma + max(h0 - gamma, -PI * 0.5);
        h1 = gamma + min(h1 - gamma, PI * 0.5);
        float sinG = sin(gamma);
        float arc = 0.25 * ((-cos(2.0 * h0 - gamma) + cosN + 2.0 * h0 * sinG) + (-cos(2.0 * h1 - gamma) + cosN + 2.0 * h1 * sinG));
        vis += projLen * arc;
    }
    RW2D(pc.dst)[id.xy] = float4(saturate(vis / float(kSlices)), p.z, 0, 0);
}

[numthreads(8, 8, 1)]
void BlurCS(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= pc.size)) return;
    Texture2D<float4> src = TEX2D(pc.src);
    float2 c = src.Load(int3(id.xy, 0)).xy;
    float sum = 0, weight = 0;
    for (int y = -2; y < 2; ++y)
        for (int x = -2; x < 2; ++x) {
            float2 s = src.Load(int3(clamp(int2(id.xy) + int2(x, y), 0, int2(pc.size) - 1), 0)).xy;
            float w = exp(-abs(s.y - c.y) / (0.02 * c.y + 0.02)) + 1e-4;
            sum += s.x * w;
            weight += w;
        }
    RW2D(pc.dst)[id.xy] = float4(sum / weight, c.y, 0, 0);
}
