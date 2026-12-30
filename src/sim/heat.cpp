#include "sim/heat.h"

#include <algorithm>

namespace aether {

static const HeatResponse kResponse[6] = {
    {0, 0, 0, 0, 0.0f},
    {2, 0, 0, 0, 1.0f},
    {4, 0, 2, 1, 1.5f},
    {6, 2, 4, 2, 2.0f},
    {8, 3, 8, 3, 3.0f},
    {10, 5, 14, 4, 4.0f},
};
const HeatResponse& heatResponse(int level) { return kResponse[std::clamp(level, 0, 5)]; }

void Heat::crime(float severity, bool witnessed) {
    value_ = std::min(value_ + severity * (witnessed ? 1.0f : 0.25f), 5.99f);
    if (witnessed && value_ >= 1.0f) {
        phase_ = HeatPhase::Pursuit;
        hidden_ = 0;
    }
    level_ = std::max(level_, static_cast<int>(value_));
}

void Heat::step(float dt, bool visible) {
    if (level_ == 0 && value_ < 1.0f) {
        value_ = std::max(0.0f, value_ - dt * 0.02f);
        phase_ = HeatPhase::Calm;
        return;
    }
    if (visible) {
        hidden_ = 0;
        phase_ = HeatPhase::Pursuit;
        value_ = std::min(value_ + dt * 0.012f, 5.99f);  // a sustained chase escalates by itself
        level_ = std::max(level_, static_cast<int>(value_));
        return;
    }
    hidden_ += dt;
    if (hidden_ < 4.0f) return;  // losing sight for a moment changes nothing
    phase_ = HeatPhase::Search;
    // Higher heat takes longer to shake: 12 s at level 1 up to 60 s at level 5 to shed one level.
    float perLevel = 12.0f * static_cast<float>(level_);
    value_ = std::max(0.0f, value_ - dt / perLevel);
    // The level only drops half a step below its threshold, so it cannot flicker at the boundary.
    if (value_ < static_cast<float>(level_) - 0.5f) {
        --level_;
        value_ = std::min(value_, static_cast<float>(level_) + 0.5f);
    }
    if (level_ == 0) phase_ = HeatPhase::Calm;
}

}  // namespace aether
