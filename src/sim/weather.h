// Weather state machine and surface-water model. Outputs feed the wetness layer and the fog volume.
#pragma once
#include <cstdint>

#include "core/math.h"

namespace aether {

enum class WeatherState : uint8_t { Clear, Overcast, Drizzle, AcidStorm, Clearing, Count };
const char* weatherName(WeatherState s);

struct WeatherOutput {
    float rainRate = 0;      // mm/h
    float wetness = 0;       // 0..1 water absorbed by porous surfaces
    float puddleLevel = 0;   // 0..1 flood level of surface depressions
    float fogDensity = 0.002f;   // ground haze extinction, 1/m
    float smogDensity = 0.004f;  // inversion layer extinction, 1/m
    float phaseG = 0.72f;    // forward-scattering lobe; droplets are more forward than dry smog
    float wind = 2;          // m/s
    float skyGlow = 0.35f;   // zenith luminance scale
};

class Weather {
public:
    explicit Weather(WeatherState s = WeatherState::Clear) : state_(s) { snap(); }
    void request(WeatherState s) { state_ = s; }
    void step(float dt);
    void snap();  // jump to the steady state of the current weather
    WeatherState state() const { return state_; }
    const WeatherOutput& out() const { return out_; }

private:
    WeatherState state_;
    WeatherOutput out_;
};

// Peak tyre-road friction for the handling model and the HUD grip gauge. Puddles add aquaplaning above
// roughly 20 m/s.
float tyreGrip(float wetness, float puddle, float speed);

}  // namespace aether
