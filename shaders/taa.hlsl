// Temporal anti-aliasing and upscaling. Dilated motion, Catmull-Rom history, YCoCg variance clip, depth-based
// disocclusion and a per-pixel sample count.
//
// Clipping alone cannot remove a dark car that has just left a row of lit windows: every 3 x 3 block holding a
// window edge spans dark to bright, so the car is a plausible colour there. The depth test catches exactly that.
#include "common.hlsli"

struct TaaPush { uint color, depth, motion, history, dst; uint historyValid; float historyWeight; float gamma; uint clampOn; uint enabled; };
AE_PUSH(TaaPush, pc);

float3 ToYCoCg(float3 c) { return float3(dot(c, float3(0.25, 0.5, 0.25)), dot(c, float3(0.5, 0, -0.5)), dot(c, float3(-0.25, 0.5, -0.25))); }
float3 FromYCoCg(float3 c) { float t = c.x - c.z; return float3(t + c.y, c.x + c.z, t - c.y); }

float3 HistoryBicubic(float2 uv, float2 size) {  // 5-tap Catmull-Rom (Jimenez 2016)
    float2 p = uv * size, c = floor(p - 0.5) + 0.5, f = p - c, f2 = f * f, f3 = f2 * f;
    float2 w0 = -0.5 * f3 + f2 - 0.5 * f, w1 = 1.5 * f3 - 2.5 * f2 + 1.0, w2 = -1.5 * f3 + 2.0 * f2 + 0.5 * f, w3 = 0.5 * f3 - 0.5 * f2;
    float2 w12 = w1 + w2, t12 = (c + w2 / w12) / size, t0 = (c - 1.0) / size, t3 = (c + 2.0) / size;
    Texture2D<float4> h = TEX2D(pc.history);
    SamplerState s = SAMP(AE_SAMP_LINEAR_CLAMP);
    float4 r = float4(h.SampleLevel(s, float2(t12.x, t0.y), 0).rgb, 1) * (w12.x * w0.y);
    r += float4(h.SampleLevel(s, float2(t0.x, t12.y), 0).rgb, 1) * (w0.x * w12.y);
    r += float4(h.SampleLevel(s, t12, 0).rgb, 1) * (w12.x * w12.y);
    r += float4(h.SampleLevel(s, float2(t3.x, t12.y), 0).rgb, 1) * (w3.x * w12.y);
    r += float4(h.SampleLevel(s, float2(t12.x, t3.y), 0).rgb, 1) * (w12.x * w3.y);
    return max(r.rgb / r.w, 0.0);
}
// Reversible tone curve: averages behave perceptually and one hot sample cannot own the neighbourhood. The knee sits
// above display white (about 3). A knee of 1 smooths bright edges a little more but loses 27% of the energy of
// one-pixel neon, and with it more than half of its bloom; 4 loses 12%.
// Next to lights far beyond white the knee rises with the peak. Their edges saturate anyway, so smoothing them gains
// nothing, while a half-covered pixel averaged at a low knee swings between "4" and "1000" and makes bloom pulse.
float3 Compress(float3 c, float knee) { return c / (knee + Max3(c)); }
float3 Expand(float3 c, float knee) { return c * knee / max(1.0 - Max3(c), 1e-4); }
float Knee(float peak) { return 4.0 + max(peak - 16.0, 0.0); }

// History alpha: whole part = depth in 12% steps, fraction = samples accumulated / 16. Both survive the 11-bit
// significand of a half float because the step count stays below 128.
float DepthStep(float viewZ) { return min(floor(6.0 * log2(max(viewZ, 0.1) * 10.0)), 126.0); }
float PackHistory(float step, float samples) { return step + min(samples, 15.0) / 16.0; }

[numthreads(8, 8, 1)]
void MainCS(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(gFrame.outputSize))) return;
    float2 uv = (float2(id.xy) + 0.5) * gFrame.invOutputSize;
    float2 src = uv * gFrame.renderSize;                       // position in render pixels, unjittered
    float2 jit = gFrame.jitter * 0.5 * gFrame.renderSize;      // where the sample grid moved to
    int2 centre = int2(floor(src + jit));
    int2 lim = int2(gFrame.renderSize) - 1;
    Texture2D<float4> color = TEX2D(pc.color);
    if (!pc.enabled) { RW2D(pc.dst)[id.xy] = float4(color.Load(int3(clamp(int2(src), 0, lim), 0)).rgb, 0); return; }

    float3 sum = 0, m1 = 0, m2 = 0, lo = 1e9, hi = -1e9;
    float weight = 0, nearest = -1, reactive = 0, peak = 0;
    int2 nearestAt = centre;
    [unroll] for (int i9 = 0; i9 < 9; ++i9) peak = max(peak, Max3(color.Load(int3(clamp(centre + int2(i9 % 3, i9 / 3) - 1, 0, lim), 0)).rgb));
    const float knee = Knee(peak);
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x) {
            int2 q = clamp(centre + int2(x, y), 0, lim);
            float4 raw = color.Load(int3(q, 0));
            float3 c = ToYCoCg(Compress(raw.rgb, knee));
            reactive = max(reactive, raw.a * (x == 0 && y == 0 ? 1.0 : 0.6));
            float2 d = float2(centre + int2(x, y)) + 0.5 - jit - src;  // sample position minus pixel centre
            float w = exp(-2.29 * dot(d, d));                          // Gaussian fit to Blackman-Harris 3.3
            sum += c * w; weight += w;
            m1 += c; m2 += c * c;
            lo = min(lo, c); hi = max(hi, c);
            float z = TEX2D(pc.depth).Load(int3(q, 0)).x;
            if (z > nearest) { nearest = z; nearestAt = q; }
        }
    float3 cur = sum / weight;
    float2 motion = TEX2D(pc.motion).Load(int3(nearestAt, 0)).xy;
    if (nearest <= 0.0) {  // sky: rotation only
        float4 c = mul(gFrame.prevViewProj, float4(ViewRay(uv + gFrame.jitter * 0.5) * 1e5, 1));
        motion = uv - (c.xy / c.w * 0.5 + 0.5);
    }
    float2 prevUv = uv - motion;
    float viewZ = nearest > 0.0 ? gFrame.nearZ / nearest : 1e5, step = DepthStep(viewZ), samples = 0;
    if (pc.historyValid && all(prevUv >= 0.0) && all(prevUv <= 1.0)) {
        // The stored depth is the nearest of a 3 x 3 block; taking the farthest of the block's corners undoes that
        // dilation. One-pixel tubes therefore never test as "uncovered" when the jitter misses them.
        int2 at = int2(prevUv * gFrame.outputSize), last = int2(gFrame.outputSize) - 1;
        static const int2 k[5] = {int2(0, 0), int2(-1, -1), int2(1, -1), int2(-1, 1), int2(1, 1)};
        float before = 0;
        [unroll] for (int i = 0; i < 5; ++i) {
            float a = TEX2D(pc.history).Load(int3(clamp(at + k[i], 0, last), 0)).a;
            before = max(before, floor(a));
            if (i == 0) samples = frac(a) * 16.0;
        }
        float expected = nearest > 0.0 ? mul(gFrame.prevViewProj, float4(ViewRay(uv) * viewZ, 1)).w : 1e5;
        if (pc.clampOn && before < DepthStep(expected) - 1.5) samples = 0;  // something nearer was here: not our history
    }
    if (samples < 0.5) { RW2D(pc.dst)[id.xy] = float4(Expand(max(FromYCoCg(cur), 0.0), knee), PackHistory(step, 1.0)); return; }

    float3 hist = ToYCoCg(Compress(HistoryBicubic(prevUv, gFrame.outputSize) * (gFrame.preExposure / gFrame.prevPreExposure), knee));
    float speed = length(motion * gFrame.outputSize);
    float clipped = 0;
    if (pc.clampOn) {
        float3 mean = m1 / 9.0, sigma = sqrt(max(m2 / 9.0 - mean * mean, 0.0));
        // Tighter box under motion: ghosts die in one or two frames, static detail keeps its slack.
        float g = lerp(pc.gamma * 1.25, pc.gamma * 0.85, saturate(speed * 0.5));
        float3 a = max(mean - g * sigma, lo), b = min(mean + g * sigma, hi);
        a = min(a, cur); b = max(b, cur);
        float3 mid = 0.5 * (a + b), ext = 0.5 * (b - a) + 1e-4, v = hist - mid, u = abs(v / ext);
        float k = max(u.x, max(u.y, u.z));
        if (k > 1.0) { hist = mid + v / k; clipped = saturate(k - 1.0); }
    }
    // Trust history less when it had to be clipped a lot, and account for how close the new sample landed.
    // A young history is averaged evenly, so uncovered pixels and hard cuts converge in a few frames.
    float alpha = max(1.0 - pc.historyWeight, 1.0 / (samples + 1.0));
    alpha = lerp(alpha, 0.20, saturate(clipped * 0.35) * saturate(speed));
    alpha *= lerp(1.0, saturate(weight * 0.62), gFrame.outputSize.x > gFrame.renderSize.x * 1.01 ? 1.0 : 0.0);
    alpha = max(alpha, 0.65 * saturate(reactive));  // rain and sparks have no motion vectors
    float3 r = lerp(hist, cur, saturate(alpha));
    RW2D(pc.dst)[id.xy] = float4(min(Expand(max(FromYCoCg(r), 0.0), knee), 64000.0), PackHistory(step, samples + 1.0));
}
