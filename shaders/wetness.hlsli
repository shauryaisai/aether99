// Physically based wet surfaces. Pure functions, unit-tested on the GPU in tests/test_gpu.cpp.
//
// Three regimes, driven by weather, per-instance wetness mask and height:
//   damp    water absorbed by the pores: base colour darkens, roughness drops a little
//   film    thin layer over the micro-relief: roughness drops, normals flatten
//   puddle  standing water: water IOR, near-mirror roughness, vertical normal plus ripples
#ifndef AETHER_WETNESS_HLSLI
#define AETHER_WETNESS_HLSLI

static const float kWaterF0 = 0.0204;        // ((1.333 - 1) / (1.333 + 1))^2
static const float kWaterRoughness = 0.045;  // calm puddle, perceptual
static const float kWaterInternal = 0.472;   // diffuse light trapped under a water surface, 1 - 0.934 / 1.333^2

// Lekner & Dorf 1988: a Lambertian base under a water film loses light because upward diffuse rays are
// totally internally reflected and hit the pigment again. Dark colours fall to ~53%, white barely changes,
// and saturation rises: exactly what wet concrete does, and what a plain "multiply by 0.5" does not.
float3 WetAlbedo(float3 dry) { return dry * (1.0 - kWaterInternal) / (1.0 - kWaterInternal * dry); }

// Reflectance of the dielectric interface once it is under water instead of air (n = 1.333).
float SubmergedF0(float f0) {
    float n = (1.0 + sqrt(f0)) / (1.0 - sqrt(min(f0, 0.98)));
    float r = (n - 1.333) / (n + 1.333);
    return r * r;
}

struct WetInput {
    float film;      // 0..1 absorbed / film water
    float puddle;    // 0..1 standing-water coverage
    float porosity;
    float3 ripple;   // world-space ripple normal, unit
    float rippleVariance;  // slope variance filtered out of the ripple normal
};

void ApplyWetness(inout Surface s, WetInput w) {
    float damp = saturate(w.film) * w.porosity * (1.0 - s.metallic);
    float covered = saturate(w.puddle);
    // Base colour: pores fill first, a puddle guarantees full wetting.
    s.baseColor = lerp(s.baseColor, WetAlbedo(s.baseColor), max(damp, covered * (1.0 - s.metallic)));
    // Film: fills the micro-relief. Smooth, sealed materials change little.
    // While it rains the film is continuous and hides more of the relief than after the rain stops.
    float film = saturate(w.film) * (1.0 - covered);
    s.roughness = lerp(s.roughness, max(s.roughness * lerp(0.46, 0.33, saturate(gFrame.rainRate / 12.0)), 0.10), film * 0.88);
    // Puddle: the visible interface is now water. F0 goes DOWN to 0.02 while roughness goes to a mirror;
    // raising F0 instead is the classic mistake that makes wet roads look like chrome.
    s.f0 = lerp(s.f0, kWaterF0, max(covered, film * 0.6));
    s.metallic *= 1.0 - covered;
    float water = sqrt(sqrt(Sq(Sq(kWaterRoughness)) + saturate(w.rippleVariance)));
    s.roughness = lerp(s.roughness, water, smoothstep(0.15, 0.85, covered));
    s.N = normalize(lerp(s.N, w.ripple, smoothstep(0.0, 0.7, covered)));
    s.coat *= 1.0 - covered;
    s.ao = lerp(s.ao, 1.0, covered * 0.7);
}

// Standing water where the flood level rises above the local surface height. `height01` includes the
// macro drainage map, so shorelines follow the aggregate rather than a soft noise blob.
float PuddleMask(float level, float height01, float feather) { return smoothstep(0.0, feather, level - height01); }

// Expanding rings from hashed drops: xy slope, z = slope variance. One layer per call.
float2 RippleLayer(float2 uv, float time, float density) {
    float2 cell = floor(uv), f = frac(uv);
    float2 slope = 0;
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x) {
            float2 c = cell + float2(x, y);
            float2 h = Hash22(c + 13.7);
            float t = time * 1.15 + h.x * 7.0;
            float life = frac(t);
            float2 h2 = Hash22(c + floor(t) * 3.17);
            if (h2.x > density) continue;
            float2 d = f - (float2(x, y) + 0.15 + 0.7 * h2);
            float r = length(d) + 1e-4;
            float front = life * 1.05;
            float wave = r - front;
            float env = smoothstep(0.24, 0.0, abs(wave)) * (1.0 - life) * (1.0 - life);
            slope += d / r * sin(wave * 23.0) * env;
        }
    return slope;
}

struct Ripple { float2 slope; float variance; };
Ripple RainRipples(float2 worldXY, float time, float rain01, float strength, float metresPerPixel, float fadePixels) {
    Ripple r;
    const float scale = 5.5;  // cells per metre
    const float wavelength = 6.2831853 / 23.0 / scale;  // about 5 cm
    // Rings narrower than a few pixels alias, so their energy moves into roughness instead.
    float visible = saturate(wavelength / max(metresPerPixel, 1e-5) / fadePixels - 0.35);
    float2 s = 0;
    if (visible > 0.0 && rain01 > 0.0) {
        s = RippleLayer(worldXY * scale, time, rain01) + 0.7 * RippleLayer(worldXY.yx * scale * 0.63 + 31.0, time * 0.87 + 0.4, rain01);
    }
    // Broad wind chop keeps flooded areas alive between drops.
    float2 q = worldXY * 0.9 + float2(time * 0.35, -time * 0.22);
    float2 chop = float2(ValueNoise(q) - ValueNoise(q + float2(0.31, 0)), ValueNoise(q + 7.7) - ValueNoise(q + float2(7.7, 8.01)));
    float amp = strength * 0.09;
    r.slope = s * amp * visible + chop * strength * 0.022;
    r.variance = Sq(amp * 0.22) * rain01 * (1.0 - visible);
    return r;
}

#endif
