// Authored emitter luminances in cd/m^2 (nits). Materials and the analytic light list read the same
// constants, so a panel's brightness on screen and the light it throws on the street stay consistent.
#pragma once

namespace aether::photometry {

constexpr float kSign = 260.0f;          // plasma / LED signage at night-time dimming
constexpr float kHolo = 150.0f;          // projected hologram panels
constexpr float kNeon = 1800.0f;         // exposed neon tube
constexpr float kWindowLit = 42.0f;      // brightest lit office window
constexpr float kLampLens = 6000.0f;     // street-lamp lens
constexpr float kTailLight = 1100.0f;    // mag-lev / vehicle tail bar
constexpr float kHeadLight = 14000.0f;   // vehicle headlight lens
constexpr float kUnderglow = 420.0f;     // hover pad
constexpr float kLightPanel = 1500.0f;   // luminous ceiling strip in an evening-dimmed lobby
constexpr float kKiosk = 190.0f;         // vending and kiosk fronts
constexpr float kStrobe = 45000.0f;      // drone strobe, 40 ms pulses
constexpr float kArcSpark = 400000.0f;   // arc spark core
constexpr float kVisor = 120.0f;         // pedestrian visor / accessory lights
constexpr float kSearchLens = 60000.0f;  // patrol searchlight lens

}  // namespace aether::photometry
