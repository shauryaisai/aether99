// GGX metallic/roughness BRDF. tests/test_gpu.cpp runs a furnace test on exactly these functions.
#ifndef AETHER_BRDF_HLSLI
#define AETHER_BRDF_HLSLI

static const float kMinRoughness = 0.03;  // smallest perceptual roughness that survives 16-bit float highlights

struct Surface {
    float3 baseColor;
    float roughness;
    float metallic;
    float f0;        // dielectric reflectance at normal incidence
    float ao;
    float coat;      // clear-coat weight, IOR 1.5
    float coatRoughness;
    float3 N;
    float3 emissive; // nits
};

// sin2 is |N x H|^2. The textbook denominator, 1 - NoH^2 (1 - a2), cancels at the peak: at roughness 0.03 one
// unit in the last place of NoH costs 28% of the highlight, which reads as sparkle on calm puddles.
float D_GGX(float NoH, float sin2, float a2) {
    float d = sin2 + NoH * NoH * a2;
    return a2 / (PI * d * d);
}
float V_SmithCorrelated(float NoV, float NoL, float a2) {
    float v = NoL * sqrt((NoV - NoV * a2) * NoV + a2);
    float l = NoV * sqrt((NoL - NoL * a2) * NoL + a2);
    return 0.5 / max(v + l, 1e-6);
}
float3 F_Schlick(float3 f0, float u) {
    float f90 = saturate(50.0 * f0.y);  // kills specular below 2% reflectance, e.g. dielectrics under water
    return f0 + (f90 - f0) * Pow5(1.0 - u);
}

// Split-sum scale (x) and bias (y); their sum is the directional albedo of a white metal. Fitted to THIS lobe:
// GGX with height-correlated Smith and alpha = roughness^2. The widely copied mobile fit belongs to another
// geometry term and is wrong by up to 57% here, which the furnace test catches. Near grazing the integral
// depends on NoV / alpha, hence the second variable. Largest error: 3.2% of the sum, 0.01 of the bias.
float2 EnvBrdf(float roughness, float NoV) {
    float r = roughness, s = NoV / (NoV + 1.4 * r * r + 1e-5);
    float3 e = float3(0.87507, 0.33165, -0.27773) + s * (float3(-0.16693, 0.55973, -2.80470) + s * float3(0.27251, -0.38280, 2.29090));
    float3 b = float3(0.83543, -1.70354, 0.92253) + s * (float3(0.51790, -1.78419, 1.21713) + s * float3(-0.37937, 3.88794, -2.47268));
    float3 rr = float3(1.0, r, r * r);
    float bias = saturate(dot(b, rr)) * Pow5(1.0 - NoV);
    return float2(saturate(dot(e, rr)) - bias, bias);
}

float3 SpecularColor(Surface s) { return lerp(s.f0.xxx, s.baseColor, s.metallic); }
float3 DiffuseColor(Surface s) { return s.baseColor * (1.0 - s.metallic); }

// Energy lost to multiple scattering between microfacets, returned as a multiplier on the specular lobe.
// Depends on the pixel only: compute it once and pass it to EvaluateLight for every light.
float3 MultiScatter(float3 f0, float roughness, float NoV) {
    float2 ab = EnvBrdf(roughness, NoV);
    float ess = ab.x + ab.y;
    return 1.0 + f0 * (1.0 / max(ess, 0.05) - 1.0);
}

struct LightSample {
    float3 Lspec;      // representative-point direction for the specular lobe
    float noL;         // diffuse cosine, horizon-wrapped for area lights
    float3 radiance;   // irradiance on a surface facing the light, already attenuated and shadowed
    float sinAlpha;    // sine of the source's angular radius
    float specScale;   // 0 where a reflection already contains the emitter
};

float3 SpecularLobe(float3 f0, float roughness, float3 N, float3 V, float3 L, float NoV) {
    float a = roughness * roughness, a2 = a * a;
    float3 H = SafeNormalize(V + L);
    float NoL = saturate(dot(N, L)), NoH = saturate(dot(N, H)), VoH = saturate(dot(V, H));
    float3 NxH = cross(N, H);
    return D_GGX(NoH, dot(NxH, NxH), a2) * V_SmithCorrelated(NoV, max(NoL, 1e-4), a2) * F_Schlick(f0, VoH) * NoL;
}

// Energy normalisation of the representative-point trick (Karis 2018). In the mirror limit the highlight
// converges to F * L_source instead of blowing up with 1 / roughness^4.
float SourceNorm(float roughness, float sinAlpha, float VoH) {
    float a = Sq(max(roughness, kMinRoughness)), a2 = a * a;
    return a2 / (a2 + 0.25 * sinAlpha * (3.0 * a + sinAlpha) / (VoH + 0.001));
}

float3 EvaluateLight(Surface s, float3 V, float NoV, float3 multiScatter, LightSample ls) {
    float3 f0 = SpecularColor(s);
    float3 fd = DiffuseColor(s) / PI * ls.noL;
    float r = max(s.roughness, kMinRoughness);
    float VoH = saturate(dot(V, SafeNormalize(V + ls.Lspec)));
    float3 fs = SpecularLobe(f0, r, s.N, V, ls.Lspec, NoV) * SourceNorm(r, ls.sinAlpha, VoH) * multiScatter;
    if (s.coat > 0.01) {
        float fc = (0.04 + 0.96 * Pow5(1.0 - VoH)) * s.coat;
        float rc = max(s.coatRoughness, kMinRoughness);
        fd *= (1.0 - fc) * (1.0 - fc);
        fs = fs * (1.0 - fc) * (1.0 - fc) + SpecularLobe(0.04, rc, s.N, V, ls.Lspec, NoV) * SourceNorm(rc, ls.sinAlpha, VoH) * s.coat;
    }
    return (fd + fs * ls.specScale) * ls.radiance;
}

#endif
