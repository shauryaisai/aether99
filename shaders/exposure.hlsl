// Histogram auto exposure. The average is taken between the 45th and 92nd percentile, so neither black
// alleys nor a handful of neon pixels drive the eye.
#include "common.hlsli"

struct ExpPush { uint src, histogram, state, pad; uint2 size; float minEv, maxEv, bias, manualEv; uint autoOn; uint reset; };
AE_PUSH(ExpPush, pc);
static const float kLogMin = -8.0, kLogMax = 16.0;  // log2 nits
static const uint kBins = 128;

[numthreads(8, 8, 1)]
void HistogramCS(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= pc.size)) return;
    float2 uv = (float2(id.xy) + 0.5) / float2(pc.size);
    float3 c = TEX2D(pc.src).SampleLevel(SAMP(AE_SAMP_LINEAR_CLAMP), uv, 0).rgb / gFrame.preExposure;
    float l = log2(max(Luma(c), 1e-5));
    uint bin = uint(saturate((l - kLogMin) / (kLogMax - kLogMin)) * float(kBins - 1) + 0.5);
    float2 q = uv - float2(0.5, 0.55);
    uint w = uint(16.0 * exp(-dot(q, q) * 3.0)) + 1u;  // centre-weighted
    RWBYTES(pc.histogram).InterlockedAdd(bin * 4u, w);
}

// state: [0] adapted EV100, [1] exposure (nits -> display linear), [2] target EV100, [3] average nits
[numthreads(1, 1, 1)]
void AdaptCS() {
    uint total = 0, i;
    for (i = 0; i < kBins; ++i) total += RWBYTES(pc.histogram).Load(i * 4u);
    float lo = 0.45 * float(total), hi = 0.92 * float(total), run = 0, sum = 0, n = 0;
    for (i = 0; i < kBins; ++i) {
        float c = float(RWBYTES(pc.histogram).Load(i * 4u));
        float a = max(run, lo), b = min(run + c, hi);
        if (b > a) { sum += (b - a) * (kLogMin + float(i) / float(kBins - 1) * (kLogMax - kLogMin)); n += b - a; }
        run += c;
    }
    float avg = exp2(n > 0.0 ? sum / n : 0.0);
    // EV100 that puts the average on middle grey. Partial adaptation keeps dark places darker than bright
    // ones, and below EV 8 the key sinks by up to 0.7 stop so that night reads as night.
    float ev = log2(max(avg, 1e-4) * 100.0 / 12.5);
    ev = lerp(ev, 5.2, 0.35);
    ev += 0.7 * saturate((8.0 - ev) / 3.0);
    float target = pc.autoOn ? clamp(ev, pc.minEv, pc.maxEv) : pc.manualEv;
    float prev = asfloat(RWBYTES(pc.state).Load(0));
    float speed = target > prev ? 3.0 : 1.2;  // eyes adapt to bright faster than to dark
    float now = (pc.reset || !pc.autoOn) ? target : prev + (target - prev) * (1.0 - exp(-gFrame.deltaTime * speed));
    float exposure = exp2(pc.bias) / (1.2 * exp2(now));
    RWBYTES(pc.state).Store4(0, asuint(float4(now, exposure, target, avg)));
    for (i = 0; i < kBins; ++i) RWBYTES(pc.histogram).Store(i * 4u, 0u);
}
