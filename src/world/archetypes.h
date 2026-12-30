// Prop archetypes. World generation refers to these ids; render/meshes.cpp builds the geometry and
// render/materials.cpp the materials. Declared bounds are checked against the meshes in tests.
#pragma once
#include <cstdint>

#include "core/math.h"

namespace aether {

enum Arch : uint16_t {
    ArchAsphalt, ArchSidewalk, ArchPlaza,
    ArchTowerConcrete, ArchTowerGlass, ArchTowerIndustrial, ArchPodium, ArchLedge,
    ArchPylon, ArchRailBeam, ArchSkybridge,
    ArchSignBlade, ArchSignWall, ArchHoloPanel, ArchNeonTube,
    ArchHvac, ArchPipe, ArchGuardrail,
    ArchBarrier, ArchBarrierDamaged, ArchBarrierRubble,
    ArchKiosk, ArchKioskDamaged, ArchKioskRubble,
    ArchDebrisCan, ArchDebrisPanel, ArchDebrisChunk,
    ArchCrowdA, ArchCrowdUmbrella,
    ArchCarGround, ArchCarHover, ArchTruckHover, ArchMaglev,
    ArchStreetLamp, ArchDrone, ArchAntenna, ArchTether, ArchRetainingWall,
    ArchDockDeck, ArchAwning, ArchPatrolCraft, ArchVent,
    ArchLobbyFloor, ArchPanel, ArchLightPanel,
    ArchCount
};

struct ArchInfo {
    const char* name;
    uint32_t category;   // AE_CAT_*
    uint32_t flags;      // AE_ARCH_*
    float maxDistance;   // metres; instances fade out by here
    Vec3 center, half;   // declared object-space bounds
};

const ArchInfo& archInfo(int id);

}  // namespace aether
