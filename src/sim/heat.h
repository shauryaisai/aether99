// Heat (wanted) escalation. The simulation owns the level; the renderer reads HeatResponse to decide how
// many searchlights, drones and strobes exist, which is what the light and shadow budgets are sized for.
#pragma once
#include <cstdint>

namespace aether {

enum class HeatPhase : uint8_t { Calm, Pursuit, Search };

struct HeatResponse {
    int groundUnits, interceptors, drones, searchlights;
    float strobeRate;  // Hz
};
const HeatResponse& heatResponse(int level);  // 0..5

class Heat {
public:
    // severity: 0.3 petty .. 2.5 major. Unwitnessed crimes register at a quarter weight.
    void crime(float severity, bool witnessed);
    void step(float dt, bool playerVisible);
    int level() const { return level_; }
    float value() const { return value_; }
    HeatPhase phase() const { return phase_; }

private:
    float value_ = 0;      // continuous 0..5.99
    float hidden_ = 0;     // seconds since last seen
    int level_ = 0;
    HeatPhase phase_ = HeatPhase::Calm;
};

}  // namespace aether
