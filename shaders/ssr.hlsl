// Half-resolution screen-space reflections, the first fallback for pixels no mirror plane covers.
// Colour comes from last frame's resolved image, so emissive signs and lit fog are already in it.
//
// Rays walk two depth pyramids. A cell is skipped when the ray stays in front of everything in it, or behind all of it by
// more than the assumed thickness; otherwise the walk descends until it compares single pixels. Nothing can be stepped
// over, so the result needs no jitter and no temporal filter. A linear march of 40 steps over 700 pixels misses blade
// signs at random, and on fast objects, whose history is off screen, that noise stays visible.
#include "lighting.hlsli"
#include "fog.hlsli"

struct SsrPush {
    uint depth, normal, motion, prevColor;
    uint prevFull;  // last frame at full resolution, for hits whose cone is thinner than a pyramid texel
    uint dst;
    uint2 size;
    float prevMips;
    uint historyValid;
    uint nearest, farthest;  // pyramids; mip n of the first covers mip n + 1 of the second
    uint2 nearSize;
    uint nearMips;
    uint emissive;
};
AE_PUSH(SsrPush, pc);

float SceneZ(float2 uv) { return LinearDepth(TEX2D(pc.depth).SampleLevel(SAMP(AE_SAMP_POINT_CLAMP), uv, 0).x); }

float Thickness(float z) { return gFrame.ssrThickness + z * 0.025; }

[numthreads(8, 8, 1)]
void MainCS(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= pc.size)) return;
    RW2D(pc.dst)[id.xy] = 0;
    if (!(gFrame.reflectionFlags & 1u) || !pc.historyValid) return;
    // Rotate through the four full-resolution pixels so TAA sees all of them.
    int2 full = min(int2(id.xy * 2u + HalfResOffset()), int2(gFrame.renderSize) - 1);
    float ndcZ = TEX2D(pc.depth).Load(int3(full, 0)).x;
    if (ndcZ <= 0.0) return;
    float4 nr = TEX2D(pc.normal).Load(int3(full, 0));
    float roughness = nr.z;
    float fade = 1.0 - smoothstep(gFrame.ssrMaxRoughness * 0.7, gFrame.ssrMaxRoughness, roughness);
    if (fade <= 0.0) return;

    float2 uv = (float2(full) + 0.5) * gFrame.invRenderSize;
    float3 p = PosFromDepth(uv, ndcZ), V = normalize(-p), N = DecodeNormal10(nr.xy);
    float3 R = reflect(-V, N);
    float viewZ = dot(p, gFrame.cameraFwd), Rz = dot(R, gFrame.cameraFwd);
    // Lifting the origin off the surface would shift every reflection by the same amount, so lift by a hair only
    // and skip the first 1.5 pixels instead: beyond them a mirror ray clears a flat floor's depth steps.
    float3 origin = p + N * (0.0005 * viewZ + 0.002);
    float len = gFrame.ssrMaxDistance;
    if (Rz < 0.0) len = min(len, (viewZ - gFrame.nearZ * 1.5) / -Rz);  // stop before the near plane

    // March in homogeneous clip space: equal screen steps, perspective-correct depth.
    float4 c0 = mul(gFrame.viewProjJit, float4(origin, 1)), c1 = mul(gFrame.viewProjJit, float4(origin + R * len, 1));
    float k0 = 1.0 / c0.w, k1 = 1.0 / c1.w;
    float2 s0 = c0.xy * k0 * 0.5 + 0.5, s1 = c1.xy * k1 * 0.5 + 0.5;
    // Clip the segment to the screen.
    float2 d = s1 - s0;
    float2 lim = select(d > 0.0, (1.0 - s0) / max(d, 1e-6), select(d < 0.0, -s0 / min(d, -1e-6), 1e6));
    float tMax = saturate(min(min(lim.x, lim.y), 1.0));
    float pixelsPerT = length(d * gFrame.renderSize);
    if (pixelsPerT * tMax < 1.0) return;
    float tMin = min(1.5 / pixelsPerT, tMax), tEps = 0.02 / pixelsPerT;

    // On screen the ray is a straight line in uv and in device depth alike.
    float z0 = gFrame.nearZ * k0, dz = gFrame.nearZ * (k1 - k0), t = tMin;
    float2 dir = select(abs(d) < 1e-9, 1e-9, d), inv = 1.0 / dir, ahead = select(dir > 0.0, 1.0, 0.0);
    float2 hitUv = 0;
    float hitZ = 0;
    bool found = false;
    uint level = 0;
    [loop] for (float i = 0; i < gFrame.ssrSteps && t < tMax && !found; i += 1.0) {
        float2 cells = float2(max(pc.nearSize >> level, 1u));
        float2 cell = clamp(floor((s0 + dir * t) * cells), 0.0, cells - 1.0);
        float2 leave = ((cell + ahead) / cells - s0) * inv;
        float tExit = max(min(min(leave.x, leave.y), tMax), t + tEps);
        float nearest = TEX2D(pc.nearest).Load(int3(int2(cell), level)).x;
        float farthest = TEX2D(pc.farthest).Load(int3(int2(cell), level + 1u)).x;
        float zIn = z0 + dz * t, zOut = z0 + dz * tExit;
        float rayNear = LinearDepth(max(zIn, zOut));
        if (min(zIn, zOut) > nearest || rayNear > LinearDepth(farthest) + Thickness(rayNear)) {
            t = tExit + tEps;
            level = min(level + 1u, pc.nearMips - 1u);
        } else if (level > 0u) {
            if (zIn > nearest) t = clamp((nearest - z0) / dz, t, tExit);  // receding ray: nothing before this depth
            --level;
        } else {
            // The smallest cell is 2 to 4 pixels wide. Compare pixels.
            float dt = (tExit - t) * 0.25, before = LinearDepth(zIn);
            [loop] for (int n = 0; n < 4 && !found; ++n) {
                float hi = t + dt * (n + 1.0), lo = hi - dt;
                float rayZ = LinearDepth(z0 + dz * hi), gap = rayZ - SceneZ(s0 + d * hi);
                if (gap > 0.0 && gap < Thickness(rayZ) + abs(rayZ - before)) {
                    [unroll] for (int b = 0; b < 3; ++b) {
                        float mid = 0.5 * (lo + hi);
                        if (LinearDepth(z0 + dz * mid) > SceneZ(s0 + d * mid)) hi = mid; else lo = mid;
                    }
                    hitUv = s0 + d * hi;
                    hitZ = SceneZ(hitUv);
                    // A ray that slips behind a lamp post is not a hit: keep walking to the wall behind it.
                    float rayHitZ = LinearDepth(z0 + dz * hi);
                    found = abs(hitZ - rayHitZ) <= Thickness(rayHitZ);
                }
                before = rayZ;
            }
            t = tExit + tEps;
        }
    }
    if (!found) return;

    float3 hitPos = PosFromDepth(hitUv, TEX2D(pc.depth).SampleLevel(SAMP(AE_SAMP_POINT_CLAMP), hitUv, 0).x);
    float3 hitN = DecodeNormal10(TEX2D(pc.normal).SampleLevel(SAMP(AE_SAMP_POINT_CLAMP), hitUv, 0).xy);
    float dist = length(hitPos - p);
    float2 prevUv = hitUv - gFrame.jitter * 0.5 - TEX2D(pc.motion).SampleLevel(SAMP(AE_SAMP_POINT_CLAMP), hitUv, 0).xy;
    float2 e = min(hitUv, 1.0 - hitUv), e2 = min(prevUv, 1.0 - prevUv);
    float edge = smoothstep(0.0, 0.07, min(min(e.x, e.y), min(e2.x, e2.y)));
    // A ray that meets a surface from behind has no data, unless that surface is a lamp: those glow all round.
    float3 glow = TEX2D(pc.emissive).SampleLevel(SAMP(AE_SAMP_POINT_CLAMP), hitUv, 0).rgb;
    float back = max(smoothstep(0.05, -0.15, dot(hitN, R)), saturate(Luma(glow) - 1.0));
    float conf = fade * edge * back * (1.0 - smoothstep(0.75, 1.0, dist / gFrame.ssrMaxDistance));
    // Cone footprint of the GGX lobe selects the mip of the blurred colour pyramid.
    float radiusPx = roughness * roughness * 1.2 * dist / (dist + viewZ) / gFrame.tanHalfFov.y * 0.25 * gFrame.renderSize.y;
    float mip = clamp(log2(max(radiusPx, 0.5)), -1.0, pc.prevMips - 1.0);
    // Both colour images are filtered, so a hit on the wall right beside a nearer tube would pick the tube up and
    // draw an outline of it. Step away from anything nearer within the filter's reach.
    float2 reach = gFrame.invRenderSize * (1.5 + 2.0 * saturate(1.0 + mip));
    float nearer = hitZ - Thickness(hitZ);
    prevUv.x += reach.x * ((SceneZ(hitUv - float2(reach.x, 0)) < nearer ? 1.0 : 0.0) - (SceneZ(hitUv + float2(reach.x, 0)) < nearer ? 1.0 : 0.0));
    prevUv.y += reach.y * ((SceneZ(hitUv - float2(0, reach.y)) < nearer ? 1.0 : 0.0) - (SceneZ(hitUv + float2(0, reach.y)) < nearer ? 1.0 : 0.0));
    float3 c = TEX2D(pc.prevColor).SampleLevel(SAMP(AE_SAMP_LINEAR_CLAMP), prevUv, max(mip, 0.0)).rgb;
    if (mip < 0.0) c = lerp(TEX2D(pc.prevFull).SampleLevel(SAMP(AE_SAMP_LINEAR_CLAMP), prevUv, 0).rgb, c, 1.0 + mip);
    c *= gFrame.preExposure / gFrame.prevPreExposure;
    // The sampled colour carries fog for the whole way from the camera to the object. The camera-to-mirror leg is
    // fogged again with the final image, so swap it for the mirror-to-object leg, as the planar pass does. Without
    // this, distant haze is counted twice and reflections brighten where the planar mirror hands over.
    if ((gFrame.fogFlags & 4u) && hitZ < gFrame.fogFar) {
        float4 f = SampleFog(hitUv, hitZ, 0.5);
        c = max(c - f.rgb, 0.0) / max(f.a, 0.2);
        c = AnalyticFog(c / gFrame.preExposure, p, hitPos) * gFrame.preExposure;
    }
    RW2D(pc.dst)[id.xy] = float4(SsrCompress(c) * conf, conf);
}
