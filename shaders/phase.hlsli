// Two-lobe Henyey-Greenstein phase function for haze, smog and rain. Integrates to 1 over the sphere.
#ifndef AETHER_PHASE_HLSLI
#define AETHER_PHASE_HLSLI
float PhaseHG(float cosTheta, float g) {
    float g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * cosTheta, 1e-4), 1.5));
}
// cosTheta between the light's travel direction and the direction towards the viewer: 1 = looking into the light.
float PhaseDual(float cosTheta, float g1, float g2, float forward) { return lerp(PhaseHG(cosTheta, g2), PhaseHG(cosTheta, g1), forward); }
#endif
