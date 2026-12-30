#include "sim/weather.h"

#include <cmath>

namespace aether {

struct Target { const char* name; float rain, haze, smog, g, wind, glow; };
static const Target kTargets[static_cast<int>(WeatherState::Count)] = {
    {"clear", 0.0f, 0.0016f, 0.0030f, 0.66f, 1.5f, 0.30f},
    {"overcast", 0.0f, 0.0034f, 0.0060f, 0.70f, 3.0f, 0.42f},
    {"drizzle", 2.5f, 0.0060f, 0.0070f, 0.74f, 4.0f, 0.46f},
    {"acid_storm", 28.0f, 0.0085f, 0.0090f, 0.78f, 9.0f, 0.55f},
    {"clearing", 0.3f, 0.0068f, 0.0040f, 0.72f, 2.5f, 0.38f},
};

const char* weatherName(WeatherState s) { return kTargets[static_cast<int>(s)].name; }

static float approach(float v, float target, float dt, float tau) { return target + (v - target) * std::exp(-dt / tau); }

// Extinction of falling rain, 1/m, from the usual power law sigma = 0.365 R^0.63 per km.
static float rainExtinction(float mmPerHour) { return 0.365e-3f * std::pow(std::max(mmPerHour, 0.0f), 0.63f); }

// Steady states of the two reservoirs under a constant rain rate.
static float wetTarget(float rain) { return 1.0f - std::exp(-rain * 1.4f); }
static float puddleTarget(float rain) { return rain / (rain + 7.0f); }

void Weather::step(float dt) {
    const Target& t = kTargets[static_cast<int>(state_)];
    out_.rainRate = approach(out_.rainRate, t.rain, dt, 14.0f);
    const float rainSigma = rainExtinction(out_.rainRate);
    out_.fogDensity = approach(out_.fogDensity, t.haze + rainSigma, dt, 22.0f);
    out_.smogDensity = approach(out_.smogDensity, t.smog, dt, 40.0f);
    out_.phaseG = approach(out_.phaseG, t.g, dt, 25.0f);
    out_.wind = approach(out_.wind, t.wind, dt, 12.0f);
    out_.skyGlow = approach(out_.skyGlow, t.glow, dt, 30.0f);
    // Surfaces wet in seconds, dry in minutes; puddles fill slower and drain slower still.
    float wt = wetTarget(out_.rainRate);
    out_.wetness = approach(out_.wetness, wt, dt, wt > out_.wetness ? 9.0f : 160.0f);
    float pt = puddleTarget(out_.rainRate);
    out_.puddleLevel = approach(out_.puddleLevel, pt, dt, pt > out_.puddleLevel ? 45.0f : 300.0f);
}

void Weather::snap() {
    const Target& t = kTargets[static_cast<int>(state_)];
    out_.rainRate = t.rain;
    out_.fogDensity = t.haze + rainExtinction(t.rain);
    out_.smogDensity = t.smog;
    out_.phaseG = t.g;
    out_.wind = t.wind;
    out_.skyGlow = t.glow;
    out_.wetness = wetTarget(t.rain);
    out_.puddleLevel = puddleTarget(t.rain);
    if (state_ == WeatherState::Clearing) {  // rain has just stopped: still soaked
        out_.wetness = 0.9f;
        out_.puddleLevel = 0.62f;
    }
}

float tyreGrip(float wet, float puddle, float speed) {
    float mu = lerp(0.95f, 0.62f, saturate(wet));
    float plane = saturate((speed - 18.0f) / 25.0f) * saturate(puddle * 1.4f);
    return mu * (1.0f - 0.55f * plane);
}

}  // namespace aether
