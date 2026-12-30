#include "world/archetypes.h"

#include "shared/gpu_types.h"

namespace aether {

// Towers, slabs and ground are unit meshes (z 0..1) scaled per instance; props are modelled in metres.
static const ArchInfo kInfo[ArchCount] = {
    {"ground_asphalt", AE_CAT_GROUND, AE_ARCH_NO_SHADOW, 1200, {0, 0, 0}, {0.5f, 0.5f, 0.02f}},
    {"ground_sidewalk", AE_CAT_GROUND, AE_ARCH_NO_SHADOW, 700, {0, 0, 0.5f}, {0.5f, 0.5f, 0.5f}},
    {"ground_plaza", AE_CAT_GROUND, AE_ARCH_NO_SHADOW, 900, {0, 0, 0}, {0.5f, 0.5f, 0.02f}},
    {"tower_concrete", AE_CAT_STRUCTURE, AE_ARCH_OCCLUDER, 4000, {0, 0, 0.5f}, {0.5f, 0.5f, 0.5f}},
    {"tower_glass", AE_CAT_STRUCTURE, AE_ARCH_OCCLUDER, 4000, {0, 0, 0.5f}, {0.5f, 0.5f, 0.5f}},
    {"tower_industrial", AE_CAT_STRUCTURE, AE_ARCH_OCCLUDER, 4000, {0, 0, 0.5f}, {0.5f, 0.5f, 0.5f}},
    {"podium", AE_CAT_STRUCTURE, AE_ARCH_OCCLUDER, 1500, {0, 0, 0.5f}, {0.5f, 0.5f, 0.5f}},
    {"ledge", AE_CAT_STRUCTURE, 0, 500, {0, 0, 0.5f}, {0.5f, 0.5f, 0.5f}},
    {"transit_pylon", AE_CAT_STRUCTURE, 0, 900, {0, 0, 6.9f}, {5.2f, 1.1f, 6.9f}},
    {"rail_beam", AE_CAT_STRUCTURE, 0, 900, {0, 0, 0.55f}, {0.95f, 16.0f, 0.75f}},
    {"skybridge", AE_CAT_STRUCTURE, 0, 1200, {0, 0, 2.6f}, {21.0f, 2.7f, 2.9f}},
    {"sign_blade", AE_CAT_EMISSIVE, 0, 900, {0, 0, 0.5f}, {0.56f, 0.56f, 0.56f}},
    {"sign_wall", AE_CAT_EMISSIVE, 0, 900, {0, 0, 0.5f}, {0.56f, 0.56f, 0.56f}},
    {"holo_panel", AE_CAT_EMISSIVE, AE_ARCH_TRANSPARENT | AE_ARCH_NO_SHADOW, 1200, {0, 0, 0.5f}, {0.5f, 0.05f, 0.5f}},
    {"neon_tube", AE_CAT_EMISSIVE, AE_ARCH_TUBE | AE_ARCH_NO_SHADOW, 600, {0, 0, 0.5f}, {1.0f, 1.0f, 0.5f}},
    {"hvac_unit", AE_CAT_PROP, 0, 220, {0, 0, 0.55f}, {0.75f, 0.50f, 0.60f}},
    {"pipe_run", AE_CAT_PROP, 0, 220, {0, 0, 0.5f}, {1.35f, 1.35f, 0.5f}},
    {"guardrail", AE_CAT_PROP, 0, 180, {0, 0, 0.52f}, {0.14f, 2.05f, 0.54f}},
    {"barrier", AE_CAT_PROP, AE_ARCH_DAMAGE, 220, {0, 0, 0.5f}, {0.36f, 1.5f, 0.55f}},
    {"barrier_damaged", AE_CAT_PROP, AE_ARCH_DAMAGE, 220, {0, 0, 0.5f}, {0.60f, 1.7f, 0.55f}},
    {"barrier_rubble", AE_CAT_PROP, 0, 160, {0, 0, 0.3f}, {1.0f, 1.9f, 0.45f}},
    {"kiosk", AE_CAT_PROP, AE_ARCH_DAMAGE, 300, {0, 0, 1.45f}, {1.45f, 1.05f, 1.50f}},
    {"kiosk_damaged", AE_CAT_PROP, AE_ARCH_DAMAGE, 300, {0, 0, 1.45f}, {1.75f, 1.35f, 1.55f}},
    {"kiosk_rubble", AE_CAT_PROP, 0, 200, {0, 0, 0.4f}, {1.8f, 1.5f, 0.6f}},
    {"debris_can", AE_CAT_DEBRIS, AE_ARCH_NO_SHADOW, 60, {0, 0, 0.06f}, {0.13f, 0.13f, 0.14f}},
    {"debris_panel", AE_CAT_DEBRIS, AE_ARCH_NO_SHADOW, 80, {0, 0, 0.06f}, {0.50f, 0.38f, 0.14f}},
    {"debris_chunk", AE_CAT_DEBRIS, AE_ARCH_NO_SHADOW, 80, {0, 0, 0.10f}, {0.26f, 0.26f, 0.20f}},
    {"crowd_walker", AE_CAT_CROWD, 0, 170, {0, 0, 0.93f}, {0.45f, 0.60f, 0.95f}},
    {"crowd_umbrella", AE_CAT_CROWD, 0, 170, {0, 0, 1.10f}, {0.72f, 0.72f, 1.15f}},
    {"car_ground", AE_CAT_TRAFFIC, 0, 420, {0, 0, 0.68f}, {1.10f, 2.45f, 0.72f}},
    {"car_hover", AE_CAT_TRAFFIC, 0, 700, {0, 0, 0.86f}, {1.35f, 2.60f, 0.70f}},
    {"truck_hover", AE_CAT_TRAFFIC, 0, 700, {0, 0, 1.6f}, {1.75f, 5.6f, 1.75f}},
    {"maglev_car", AE_CAT_TRAFFIC, 0, 900, {0, 0, 1.7f}, {1.60f, 11.2f, 1.8f}},
    {"street_lamp", AE_CAT_PROP, 0, 320, {0.95f, 0, 4.2f}, {1.25f, 0.24f, 4.3f}},
    {"drone", AE_CAT_TRAFFIC, 0, 350, {0, 0, 0.0f}, {0.85f, 0.85f, 0.32f}},
    {"antenna", AE_CAT_PROP, 0, 900, {0, 0, 0.5f}, {1.6f, 1.6f, 0.5f}},
    {"orbital_tether", AE_CAT_STRUCTURE, AE_ARCH_TUBE | AE_ARCH_NO_SHADOW, 6000, {0, 0, 0.5f}, {1.0f, 1.0f, 0.5f}},
    {"retaining_wall", AE_CAT_STRUCTURE, 0, 600, {0, 0, 0.5f}, {0.5f, 0.5f, 0.5f}},
    {"dock_deck", AE_CAT_GROUND, AE_ARCH_NO_SHADOW, 900, {0, 0, 0}, {0.5f, 0.5f, 0.02f}},
    {"awning", AE_CAT_PROP, 0, 220, {0, -0.8f, 0.0f}, {2.05f, 0.85f, 0.32f}},
    {"patrol_craft", AE_CAT_TRAFFIC, 0, 1500, {0, 0, 0}, {3.4f, 6.3f, 1.8f}},
    {"steam_vent", AE_CAT_PROP, 0, 160, {0, 0, 0.6f}, {0.62f, 0.62f, 0.65f}},
    {"lobby_floor", AE_CAT_GROUND, AE_ARCH_NO_SHADOW, 400, {0, 0, 0}, {0.5f, 0.5f, 0.02f}},
    {"composite_panel", AE_CAT_STRUCTURE, 0, 400, {0, 0, 0.5f}, {0.5f, 0.5f, 0.5f}},
    {"light_panel", AE_CAT_EMISSIVE, AE_ARCH_NO_SHADOW, 400, {0, 0, 0.5f}, {0.5f, 0.5f, 0.5f}},
};

const ArchInfo& archInfo(int id) { return kInfo[id]; }

}  // namespace aether
